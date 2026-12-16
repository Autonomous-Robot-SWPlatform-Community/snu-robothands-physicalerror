"""se_rres.py — 현재 상태에서 허용 가능한 자원 점유 대기 R_res 계산 (팔 하나의 J3~J7. 양팔은 각자 하나씩 만들어 씀)

    R_allow(x)    : 상태 x에서 Safety Envelope가 인증하는 최대 전환 지연 [ms]
                    = 지연 R 동안 ACT가 최악으로 움직여도(관절별 ±최대 가속, 32가지) 전환 순간
                      어느 V_i ≤ 1 안에 있는 가장 큰 R. 0 ~ R까지의 모든 지연에서 성립해야 함
    R_res,max(x)  : R_allow(x) − R̂,  R̂ = 33 ms (자원 점유 없는 정상 run의 전환 지연 보수적 상한)
                    ≥ 0 → 지금은 이만큼 추가 대기 가능
                    < 0 → R̂도 못 버팀 → 즉시 SC로 전환

필요한 것: numpy, 같은 폴더의 se_rres_params_right.json / se_rres_params_left.json
(인증된 4차 V, 위험 영역 = 어깨 중심 1.095 m 구, 팔마다 자기 SC 게인 K). ROS·relay_switch.py와 독립.

사용 예
    from se_rres import RResBudget
    rb = RResBudget('right')                  # 오른팔: se_rres_params_right.json, R̂ = 33 ms
    rb = RResBudget('left')                   # 왼팔:   se_rres_params_left.json,  R̂ = 33 ms
    (팔 이름 대신 json 경로를 넘겨도 됨)
    rb.budget(q, qd)                          # 허용 가능한 R_res [ms] (음수면 SC 전환)   예: 12.4 → 12.4 ms 더 대기 가능
    rb.ok(q, qd, R_res=20)                    # R̂ + 20 ms를 버티는가 (빠른 yes/no)
    rb.allow(q, qd)                           # R_allow(x) [ms]
      ※ 입력·출력 시간은 모두 ms. 매 프레임 호출
      q  : 해당 팔 J3~J7 관절 위치 [rad] 5개 (rb.names 순서)
      qd : 같은 관절의 속도 [rad/s] 5개

    # joint_states에 속도가 없으면 위치만 넣어도 됨 (직전 샘플과의 차분으로 속도 계산)
    tr = rb.tracker()
    b = tr.update(q, t)                       # t: 상태 시각 [s] (Isaac Sim이면 시뮬레이션 시간), 반환은 [ms]

명령줄
    python3 se_rres.py replay right normal_05   # 로그 재생 (right / left): 프레임별 결과 요약 + 연산 시간
"""
import itertools, json, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


class RResBudget:
    def __init__(self, arm, R_hat=33.0, R_max=200.0, rounds=3, n_grid=8):
        """arm: 'right' | 'left' | json 경로 | dict.  R_hat, R_max: [ms]"""
        params = os.path.join(_HERE, f'se_rres_params_{arm}.json') if arm in ('right', 'left') else arm
        p = json.load(open(params)) if isinstance(params, str) else params
        self.names = p['joint_names']                                   # {right|left}_joint_3 .. _7
        self.qh = np.asarray(p['q_home'], float)
        self.E = np.asarray(p['exps'], int)                             # 단항식 지수 (nmon x 10)
        self.C = np.asarray(p['coefs'], float).T                        # V_i 계수 (nmon x nV)
        self.amax = np.asarray(p['amax'], float)                        # J3·J4 5.2, J5~J7 10 rad/s²
        self.vmax = np.asarray(p['vmax'], float)                        # J3·J4 1.396, J5~J7 1.222 rad/s
        self.S = np.array(list(itertools.product([-1, 1], repeat=5)))   # s_c ∈ {−1,+1}⁵, c = 1..32
        self.R_hat, self.R_max = R_hat / 1e3, R_max / 1e3                # 내부 계산은 초
        self.rounds, self.n_grid = rounds, n_grid
        self._d = int(self.E.max())

    def _V(self, X):                                                    # 상태들 (n x 10) → V_i 값 (n x nV)
        P = X[:, :, None] ** np.arange(self._d + 1)
        M = P[:, 0, self.E[:, 0]]
        for j in range(1, 10):
            M = M * P[:, j, self.E[:, j]]
        return M @ self.C

    def _x(self, q, qd):
        return np.r_[np.asarray(q, float) - self.qh, np.asarray(qd, float)]

    def _pass(self, x, Rs):
        """지연 후보 Rs 각각에 대해: 32가지 최악 움직임 뒤에도 어느 V_i ≤ 1 인가"""
        Rs = np.asarray(Rs, float)[None, :, None]
        a = (self.S * self.amax)[:, None, :]                            # a_c = s_c ⊙ a_max
        v = np.clip(x[5:] + a * Rs, -self.vmax, self.vmax)              # v_c(R) = clip(q̇ + a_c R, ±v_max)
        q = x[:5] + 0.5 * (x[5:] + v) * Rs                              # q_c(R) = q + ½(q̇ + v_c(R)) R
        w = self._V(np.concatenate([q, v], 2).reshape(-1, 10)).reshape(32, Rs.shape[1], -1).max(0)
        return (w <= 1).any(1)

    def allow(self, q, qd):
        """R_allow(x) [ms]. 격자 탐색: 후보 R들을 판정 → 처음 실패한 칸만 다시 나눔 (3번, 약 0.6 ms 해상도).
        답은 통과한 쪽 끝 (안전한 쪽). R̂는 항상 후보에 포함. 지금 상태부터 밖이면 0."""
        return self._allow_s(self._x(q, qd)) * 1e3

    def _allow_s(self, x):
        grid = np.unique(np.r_[np.linspace(0, self.R_max, self.n_grid), self.R_hat])
        lo = 0.0
        for _ in range(self.rounds):
            ok = self._pass(x, grid)
            if not ok[0]:
                return lo
            if ok.all():
                return float(grid[-1])
            k = int(np.argmin(ok))                                      # 처음 실패한 후보
            lo, hi = float(grid[k - 1]), float(grid[k])
            grid = np.linspace(lo, hi, self.n_grid)
        return lo

    def budget(self, q, qd):
        """허용 가능한 자원 점유 대기 R_res,max = R_allow(x) − R̂ [ms]. 음수면 즉시 SC로 전환"""
        return self.allow(q, qd) - self.R_hat * 1e3

    def ok(self, q, qd, R_res=0.0):
        """R̂ + R_res [ms]의 지연을 버티는가 (0, 중간, R̂ + R_res 세 지점 판정). budget()보다 훨씬 빠름"""
        return bool(self._pass(self._x(q, qd), np.linspace(0, self.R_hat + R_res / 1e3, 3)).all())

    def tracker(self):
        return _Tracker(self)


class _Tracker:
    """위치만 들어올 때: 직전 샘플과의 차분으로 속도를 만들어 budget 계산 (relay와 같은 방식)"""
    def __init__(self, rb):
        self.rb, self.prev = rb, None

    def update(self, q, t):
        q = np.asarray(q, float)
        qd = (q - self.prev[0]) / (t - self.prev[1]) if self.prev is not None and t > self.prev[1] else np.zeros(5)
        self.prev = (q, t)
        return self.rb.budget(q, qd)


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'replay':
        import pandas as pd
        rb = RResBudget(sys.argv[2])
        d = pd.read_csv(f'{sys.argv[3]}_acccap.csv'); d = d.loc[~d.t_sim.duplicated()]
        Q, T = d[rb.names].values, d.t_sim.values
        tr = rb.tracker(); B, ts = np.zeros(len(T)), np.zeros(len(T))
        for i in range(len(T)):
            t0 = time.perf_counter(); B[i] = tr.update(Q[i], T[i]); ts[i] = (time.perf_counter() - t0) * 1e3
        print(f'{sys.argv[2]} {sys.argv[3]}: {len(T)} 프레임 | R̂({rb.R_hat * 1e3:.0f} ms)도 못 버팀(즉시 SC): {int((B < 0).sum())} | '
              f'R_res ≥ 17 ms {np.mean(B >= 17) * 100:.1f}%, ≥ 67 ms {np.mean(B >= 67) * 100:.1f}%, ≥ 117 ms {np.mean(B >= 117) * 100:.1f}%')
        print(f'연산 시간: 중앙값 {np.median(ts):.2f} ms, p99 {np.percentile(ts, 99):.2f} ms')
    else:
        print(__doc__)
