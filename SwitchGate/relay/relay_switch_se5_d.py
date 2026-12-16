"""relay_switch_se5_d.py — 실험 D 용 사본 (2026-12-05). 원본 relay_switch_se5.py 는 그대로.

원본과 달라진 것 (SE5_B_SRC=gate 일 때만 의미 있음, 두 환경변수를 안 주면 원본과 같게 동작)
  SE5D_MUST      보류 불가(필수) job 의 순번 목록, 예 "2" 또는 "1,3". run 안에서 gate 에 들어온 일반(normal) job 을
                 1 부터 센 번호. 이 job 은 SE5_ADMIT 판정 없이 항상 allow (기록 decision = must)
                 (gate/generator 에는 우선순위·필수 개념이 없어서 relay 쪽에서 지정)
  SE5D_WATCH_AFTER_RESUME  1 이면 전환 판정을 AI 재개 뒤에만 (기본 0 = 원래대로)
  SE5D_KEEP_JOB  1 이면 keep 모드에서 b 를 '그 job 의 예상 길이' 동안만 유지 (job 마다 SE5_KEEP = job 길이와 같음)
                 0 (기본) 이면 원본처럼 SE5_KEEP 사용

--- 아래는 원본 설명 ---
relay_switch_se5.py — relay_switch_se4.py + 실험 1(동적 SE) / 실험 2(자원 보류) 장치  (2026-12-03)

se4 와 달라진 것 (나머지는 se4 와 같음, se4 원본은 그대로 둠)
  - 전환 지연을 r0 + b 로 나눔. r0 = SE5_R0 (고정, 기본 33 ms = 기존 R̂), b = 추가 블로킹 [ms]
  - b 를 시간표로 바꿈 (SE5_B): "0:0,5:0,10:0,15:15" 또는 "(0,0) (5,0) ..." 또는 [[t,b],...] 가 든 json/yaml 파일
      t = 기준 시각(SE5_T0)부터 지난 실제 시간 [s], b [ms]. 기준 시각 전에는 b = 0
  - 판정: SAFETY 점수를 지연 r0 + b_judge 로 계산
      SE5_DYNAMIC=1 (동적): b_judge = 지금 b      SE5_DYNAMIC=0 (정적): b_judge = 0 (r0 만)
  - 실제 지연 주입 (SE5_DELAY=1): 이탈 판정 뒤 시뮬 시간으로 b ms 동안 AI 명령(오류 포함)이 계속 나가고,
      그 다음 '그때 상태'에서 SC 시작 (= backup 이 앞 작업 끝날 때까지 기다린 상황). 모드 이름 se_wait
      (se4 의 SE4_RRES 는 판정만 바꾸고 실제로 늦추지는 않았음. se5 에서는 SE4_RRES 안 씀)
  - [실험 2] 후보 작업 (SE5_CAND = "t:b_job,..." 같은 형식): 시각 t 에 길이 b_job 인 작업이 들어오면
      지금 상태의 여유 margin = min(양팔 R_allow(x)) - r0 [ms] 를 계산해서
      margin >= max(b, b_job) + T_d 이면 허용 → b 가 b_job 으로 올라감 (SE5_KEEP 초 동안, 0 = 끝까지)
      아니면 보류 → b 그대로.   SE5_ADMIT=on: 위 규칙 / off: 전부 허용 (보류 기능 없음, 비교군)
      SE5_GATE_CAND=1 이면 gate(/resource_gate/requests) 에도 요청을 넣고 허용=allow true, 보류=allow false 를 보냄
  - 기록: 매 프레임 로그 끝에 b_now, b_judge 열 추가.  사건 기록 SE5_EVLOG (기본 <log_dir>/se_test/se5_events.csv):
      b 변화, 후보 판단(여유·결정), 이탈 판정, SC 시작 (그 순간 min V_i: > 1 이면 안전 복귀 가능 영역 밖 = 보증 깨짐)

새 환경 변수 (se5)
  SE5_R0        r0 [ms] (기본 33)
  SE5_B         b 시간표 (기본 "0"). 숫자 하나면 처음부터 끝까지 그 값
  SE5_T0        시간표·후보의 기준 시각: fault (/fault_cmd on, 기본) | resume (AI 재개) | noise (/noise_cmd on) | start
  SE5_DYNAMIC   1 동적 (기본) / 0 정적
  SE5_B_JUDGE   판정에 쓰는 b 를 고정 [ms] (실험 2: r0 + 예상 지연으로 SE 고정). 숫자 또는 시간표 '(0,0) (15,30)'.
                기준 시각(SE5_T0) 전에는 0. 주면 SE5_DYNAMIC 무시
  SE5_DELAY     1 실제 지연 주입 (기본) / 0 판정만
  SE5_CAND      후보 작업 시간표 (기본 없음)    SE5_ADMIT  on (기본) | off
  SE5_TD        다음 감지·판정까지 시간 상한 T_d [ms] (기본 16.7 = 물리 1스텝)
  SE5_KEEP      허용된 b 를 유지할 시간 [s] (기본 0 = run 끝까지)
  SE5_GATE_CAND 1 이면 후보를 gate 에도 제출 (gate 는 backend=mock, decision_mode=external 로 켜기)
  SE5_EVLOG     사건 기록 csv
  SE5_CLOCK     지연을 재는 시계 sim | wall (기본: SE_VEL_SCALE=off 면 sim, 아니면 wall). 실험 1·2 는 sim 권장 (README)
  SE5_B_SRC     hard (기본: 시간표·허용 후보를 relay 가 직접) | gate (자원 관리 모듈 gate 연동):
                  gate 에 들어온 일반 작업을 양팔 여유로 allow true/false (보류는 SE5_HOLD_TTL 초 뒤 cancel),
                  b = gate 에서 실행 중인 작업의 남은 시간, 이탈 때 gate 에 backup 요청 → gate 가 잰 대기시간만큼 SC 늦춤
                  보정 작업(kind=calibration)은 항상 허용. 시작 때 남은 대기 작업 취소, backup 잠금이면 resume_normal
  SE5_HOLD_TTL (1 s), SE5_BACKUP_ITERS (20, 512x512 행렬곱), SE5_BACKUP_TIMEOUT (3 s), SE5_MOCK_MS (1)

설치 확인 (Isaac Sim 없이):  python3 relay_switch_se5.py selftest

--- 아래는 se4 설명 ---
relay_switch_se4.py — relay_switch_se3_t.py 에 SE 최종본(11/30, 양팔 SAFETY + PATH)을 붙인 버전

relay_switch_se3_t.py 와 달라진 것
  - SE: se_monitor_v3 대신 SE 담당자 최종본 (se_final/ 폴더의 se_rres.py, se_path.py, json 4개), 기본 양팔
      SAFETY 층: J3~J7 위치·속도로 '전환 지연 33 ms (+ SE4_RRES ms) 를 버티는가'. 점수 <= 1 이면 통과 (RResBudget.ok 와 같은 판정)
      PATH 층  : J1~J7 자세가 정상 자세 목록에서 문턱(오른팔 0.60 / 왼팔 0.80 rad)보다 멀면 이탈
      규칙     : 어느 팔이든 두 층 중 하나라도 이탈 → SC. SC 는 양팔 각자 u = Kx (json 의 K) 로 home 복귀
  - SC 첫 명령을 판정 즉시 보냄 (SE4_SC_NOW=1). 원래는 다음 30 Hz tick 까지 최대 33 ms 기다렸음
  - [실험 a] 팔 뻗기 오류 주입: /fault_cmd 'on' 을 받으면 AI 명령 중 SE4_FAULT 관절 값을 바꿔서 보냄
      기본 right_joint_2=0, right_joint_4=0, right_joint_6=0 → 오른팔 어깨를 바깥으로 들고 팔꿈치·손목을 쭉 폄
      (Gen3 가속도·속도 캡은 그대로 거침 → 한계 안에서 가장 빠르게 뻗음)
  - 로그 열: 팔마다 SAFETY 점수(score_), PATH 거리(path_dev_), 통과 여부, 관절 위치 J1~J7(q_), SE 에 넣은 속도 J3~J7(qd_), fault
  그대로인 것: 가속도 캡, 오른팔 출발 자세 맞추기, R 측정, gate 연결(SE_GATE), evaluate_cans, SE_ACTION(sc/log/hold/home)

새 환경 변수
  SE4_DIR          SE 최종본 폴더 (기본: 이 파일 옆 se_final/)
  SE4_ARMS         감시할 팔 (기본 right,left)
  SE4_RRES         추가 지연 [ms] (기본 0 → 정적 SE, 33 ms 기준)
  SE4_FAULT        오류 주입할 관절=값 (기본 right_joint_2=0,right_joint_4=0,right_joint_6=0)
  SE4_FAULT_AFTER  /fault_cmd on 을 받고 몇 초 뒤 시작할지 (기본 0)
  SE4_SC_NOW       1: SC 첫 명령 즉시 (기본) / 0: 원래처럼 다음 30 Hz tick
  (run_one.sh 에 있는 SE_ARMS, SE_R, SE_PARAMS 는 이 파일에서 안 씀)

설치 확인 (Isaac Sim 없이):  python3 relay_switch_se4.py selftest
"""
import os, sys, time, json, csv
import numpy as np, h5py
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
from paths import get as sg_path   # noqa: E402  (SwitchGate/config/paths.yaml)
E = sg_path('act_dataset_dir')
LOG_DIR = sg_path('log_dir')
TOP2 = float(os.environ.get('TOP2', 0.15))
TH = float(os.environ.get('RTH', 0.2))
MIN = float(os.environ.get('RMIN', 10))
T2 = 'ewellix_lift_top2_joint'
# ---- Safety Envelope settings ----------------------------------------------------------------
SE_ON = os.environ.get('SE', '1') == '1'                        # 0: original relay behaviour only
SE4_DIR = os.path.expanduser(os.environ.get('SE4_DIR', os.path.join(HERE, 'se_final')))
SE4_ARMS = tuple(a.strip() for a in os.environ.get('SE4_ARMS', 'right,left').split(',') if a.strip())
SE4_RRES = float(os.environ.get('SE4_RRES', 0))                 # 추가 지연 [ms] (동적 SE 실험용, 실험 a 는 0)
SE_PATH = os.environ.get('SE_PATH', '1') == '1'                 # 0: SAFETY 층만
SE4_SC_NOW = os.environ.get('SE4_SC_NOW', '1') == '1'
SE4_FAULT = {k.strip(): float(v) for k, v in (p.split('=', 1) for p in
             os.environ.get('SE4_FAULT', 'right_joint_2=0,right_joint_4=0,right_joint_6=0').split(',') if '=' in p)}
SE4_FAULT_AFTER = float(os.environ.get('SE4_FAULT_AFTER', 0))
# sc  : run the certified safety controller u = K x (streamed as position commands) -> arm returns home
# hold: freeze at the trigger posture   home: old straight interpolation to home   log: never intervene, only log
SE_ACTION = os.environ.get('SE_ACTION', 'sc')
SE_ACC_CAP = os.environ.get('SE_ACC_CAP', '1') == '1'          # cap AI arm commands to Gen3 accel / velocity limits
SE_LOG = os.path.expanduser(os.environ.get('SE_LOG', os.path.join(LOG_DIR, f'se_log_{time.strftime("%y%m%d_%H%M%S")}.csv')))
SE_RLOG = os.path.expanduser(os.environ.get('SE_RLOG', os.path.join(LOG_DIR, 'se_test', 'r_timing.csv')))
SE_CAP_CLOCK = os.environ.get('SE_CAP_CLOCK', 'wall')
SE_CAP_SYNC = os.environ.get('SE_CAP_SYNC', 'msg')
SE_CAP_ARMS = tuple(os.environ.get('SE_CAP_ARMS', 'left,right').split(','))
SE_VEL_SCALE = os.environ.get('SE_VEL_SCALE', 'off')
SE_GATE = os.environ.get('SE_GATE', '0') == '1'
SE_GATE_LOAD = os.environ.get('SE_GATE_LOAD', '0') == '1'
SE_GATE_ITERS = int(os.environ.get('SE_GATE_ITERS', 20))
SE_GATE_LOG = os.path.expanduser(os.environ.get('SE_GATE_LOG', os.path.join(LOG_DIR, 'se_test', 'gate_backup.csv')))
if SE_CAP_SYNC == 'step':
    SE_CAP_CLOCK = 'sim'          # step 박자는 시뮬 시계로만 의미가 있음


# ---- se5: 실험 1 (동적 SE) / 실험 2 (자원 보류) -------------------------------------------------
def parse_timeline(s):
    """'0:0,5:0,15:15' / '(0,0) (5,0)' / '15' / json·yaml 파일 ([[t,b],...] 또는 {timeline: [...]}) → [(t_s, b_ms)] 정렬"""
    import re
    s = (s or '').strip()
    if not s:
        return []
    p = os.path.expanduser(s)
    if os.path.isfile(p):
        txt = open(p).read()
        try:
            data = json.loads(txt)
        except ValueError:
            import yaml
            data = yaml.safe_load(txt)
        if isinstance(data, dict):
            data = next(iter(data.values()))
        pairs = [(float(t), float(b)) for t, b in data]
    else:
        nums = [float(x) for x in re.findall(r'-?\d+(?:\.\d+)?', s)]
        if len(nums) == 1:
            return [(0.0, nums[0])]
        if len(nums) % 2:
            raise ValueError(f'시간표 숫자 개수가 홀수: {s!r} → (t, b) 쌍으로 적기')
        pairs = list(zip(nums[0::2], nums[1::2]))
    if any(b < 0 for _, b in pairs):
        raise ValueError(f'b 는 0 이상: {pairs}')
    return sorted(pairs)


def timeline_at(tl, t):
    """시각 t[s] 의 b: t 이하인 마지막 칸. t 가 None(기준 시각 전) 이거나 첫 칸 전이면 0"""
    b = 0.0
    if t is None:
        return b
    for ti, bi in tl:
        if ti <= t:
            b = bi
    return b


def admit(margin_ms, b_now, b_job, td_ms, mode):
    """후보 작업 허용 판단: margin = min(양팔 R_allow) - r0. 허용되면 블로킹은 max(b_now, b_job)"""
    b_after = max(b_now, b_job)
    fits = margin_ms >= b_after + td_ms
    return (True if mode == 'off' else fits), fits, b_after


# 실험 D5: 1 이면 정적 SE(SE5_DYNAMIC=0)일 때만 보류 판단이 job 길이를 안 보고 '지금 정적 SE 기준 안전한지'만 봄
# (허용 = 여유 >= T_d, 즉 b_now·b_job 을 0 으로 보고 판단). 동적 SE 는 항상 원래 규칙. 기본 0 = 원래대로
SE5D_ADMIT_STATIC = os.environ.get('SE5D_ADMIT_STATIC', '0') == '1'


def admit_d(margin_ms, b_now, b_job, td_ms, mode):
    """admit 와 같되, SE5D_ADMIT_STATIC=1 이고 정적 SE 면 허용 여부만 b=0 기준으로 판단 (b_after 는 실제 값)"""
    ok, fits, b_after = admit(margin_ms, b_now, b_job, td_ms, mode)
    if SE5D_ADMIT_STATIC and not SE5_DYNAMIC:
        ok, fits, _ = admit(margin_ms, 0.0, 0.0, td_ms, mode)
    return ok, fits, b_after


SE5_R0 = float(os.environ.get('SE5_R0', 33))
SE5_B = parse_timeline(os.environ.get('SE5_B', '0'))
SE5_T0 = os.environ.get('SE5_T0', 'fault')
SE5_DYNAMIC = os.environ.get('SE5_DYNAMIC', '1') == '1'
# 판정에 쓰는 b 를 고정값으로 (실험 2: '지연에 의한 SE 고정' = r0 + 예상 지연으로 만든 SE 를 내내 사용). 주면 SE5_DYNAMIC 무시
# 시간표도 됨 ('(0,0) (15,30)'). 기준 시각(SE5_T0) 전에는 0 → 그 전 왼팔 작업 중에 오검출 안 나게
SE5_B_JUDGE = parse_timeline(os.environ['SE5_B_JUDGE']) if os.environ.get('SE5_B_JUDGE', '') != '' else None
SE5_DELAY = os.environ.get('SE5_DELAY', '1') == '1'
SE5_CAND = parse_timeline(os.environ.get('SE5_CAND', ''))
SE5_ADMIT = os.environ.get('SE5_ADMIT', 'on')
SE5_TD = float(os.environ.get('SE5_TD', 16.7))
SE5_KEEP = float(os.environ.get('SE5_KEEP', 0))
SE5_GATE_CAND = os.environ.get('SE5_GATE_CAND', '0') == '1'
SE5_EVLOG = os.path.expanduser(os.environ.get('SE5_EVLOG', os.path.join(LOG_DIR, 'se_test', 'se5_events.csv')))
# 지연을 재는 시계: sim (시뮬 시간, SE_VEL_SCALE=off 와 짝) | wall (실제 시간, SE_VEL_SCALE=auto 와 짝)
SE5_CLOCK = os.environ.get('SE5_CLOCK', 'sim' if SE_VEL_SCALE == 'off' else 'wall')
# b 의 출처: hard (시간표 + 허용된 후보를 relay 가 직접) | gate (자원 관리 모듈 gate 의 실제 실행 상태)
SE5_B_SRC = os.environ.get('SE5_B_SRC', 'hard')
SE5_HOLD_TTL = float(os.environ.get('SE5_HOLD_TTL', 1.0))         # gate 모드: 보류한 작업을 이 시간[s] 뒤 cancel
SE5_BACKUP_ITERS = int(os.environ.get('SE5_BACKUP_ITERS', 20))     # gate 모드: backup 작업 (512x512 행렬곱 횟수)
SE5_BACKUP_TIMEOUT = float(os.environ.get('SE5_BACKUP_TIMEOUT', 3.0))
SE5_MOCK_MS = float(os.environ.get('SE5_MOCK_MS', 1.0))            # gate 모드 relay 후보: mock_iteration_ms 와 같게
# gate 모드에서 b 를 정하는 방식: keep = gate 가 실제로 시작한 작업의 길이를 b 로 올리고 유지 (SE5_KEEP, 처음 설명 방식)
#                                remaining = 지금 실행 중 작업의 남은 시간, SC 는 gate 가 잰 backup 대기시간만큼 늦춤
SE5_GATE_B = os.environ.get('SE5_GATE_B', 'keep')
SE5_GEN = os.environ.get('SE5_GEN', '0') == '1'      # 1: 기준 시각(SE5_T0)에 generator /workload/start, 끝날 때 stop
# 실험 D: 보류 불가(필수) job 순번, job 마다 b 유지 시간 = job 길이
SE5D_MUST = {int(x) for x in os.environ.get('SE5D_MUST', '').replace(' ', '').split(',') if x}
SE5D_KEEP_JOB = os.environ.get('SE5D_KEEP_JOB', '0') == '1'
# 1 이면 이탈 판정(SC 전환)을 AI 재개(오른팔 출발 자세 도착) 뒤에만 함. 기본 0 = 원래대로 AI 모드 내내.
# (재개 전 정상 작업 중 오른팔 오검출로 SC → run 무효가 되는 것을 막기 위함. 점수 계산·기록은 그대로)
SE5D_WATCH_AFTER_RESUME = os.environ.get('SE5D_WATCH_AFTER_RESUME', '0') == '1'
# 실험 D3 방법 3 (실행 시간 초과): 0 이 아니면 SE5D_CAND_FAULT job 의 실제 실행 길이 [ms] (반복 수를 이걸로 계산).
# 신청 길이(expected_duration_ms, 보류 판정에 쓰임)는 SE5D_CAND_FAULT 의 값 그대로. 기본 0 = 원래대로
SE5D_ACTUAL_MS = float(os.environ.get('SE5D_ACTUAL_MS', 0) or 0)
# 실험 D3 방법 3: remaining 모드에서 실행 중 job 이 신청 길이를 넘기면 남은 시간 추정을 0 대신 이 값 [ms] 으로
# (b = max(신청 − 경과, 이 값), 동적 SE 가 초과 실행을 반영하게). 기본 0 = 원래대로
SE5D_OVERRUN_B = float(os.environ.get('SE5D_OVERRUN_B', 0) or 0)
# 오류 기준 job 시간표 "dt:ms,..." (dt = 오류 시작 예정 시각 기준 초, 음수 = 전. -SE4_FAULT_AFTER 보다 앞은 불가)
# gate 에 행렬 SE5D_CAND_MATRIX, 반복 = ms / SE5D_ITER_MS 로 요청 (SE5D_ITER_MS 는 0단계 보정 job 에서 잰 1회 시간)
SE5D_CAND_FAULT = parse_timeline(os.environ.get('SE5D_CAND_FAULT', '').replace(',', ' '))
SE5D_CAND_MATRIX = int(os.environ.get('SE5D_CAND_MATRIX', 512))
SE5D_ITER_MS = float(os.environ.get('SE5D_ITER_MS', 0) or 0)
assert not SE5D_CAND_FAULT or SE5D_ITER_MS > 0, 'SE5D_CAND_FAULT 를 쓰면 SE5D_ITER_MS (반복 1회 ms) 필요'
assert SE5_GATE_B in ('keep', 'remaining'), 'SE5_GATE_B = keep | remaining'
assert SE5_CLOCK in ('sim', 'wall'), 'SE5_CLOCK = sim | wall'
assert SE5_B_SRC in ('hard', 'gate'), 'SE5_B_SRC = hard | gate'
assert SE5_T0 in ('fault', 'resume', 'noise', 'start'), 'SE5_T0 = fault | resume | noise | start'
assert SE5_ADMIT in ('on', 'off'), 'SE5_ADMIT = on | off'
if 'SE4_RRES' in os.environ:
    print('[SE5] SE4_RRES 는 se5 에서 안 씀 → SE5_B 로 b 를 주기')
SE4_RRES = 0.0
# -----------------------------------------------------------------------------------------------
sys.path.insert(0, SE4_DIR)
from se_rres import RResBudget      # noqa: E402  (SE 담당자 최종본, 수정 안 함)
from se_path import PathLayer       # noqa: E402
try:
    from scipy.linalg import expm
except ImportError:                 # numpy-only fallback (scaling and squaring, Taylor) — se_monitor_v3 와 같음
    def expm(M):
        n = max(0, int(np.ceil(np.log2(max(np.abs(M).sum(1).max(), 1e-12)))) + 1)
        A = M / 2 ** n; X = np.eye(len(M)); T = np.eye(len(M))
        for k in range(1, 20):
            T = T @ A / k; X = X + T
        for _ in range(n):
            X = X @ X
        return X

names = ['ewellix_lift_top_joint', 'pan_joint', 'tilt_joint'] \
    + [f'left_joint_{i}' for i in range(1, 8)] + [f'right_joint_{i}' for i in range(1, 8)] \
    + [f'left_hand_joint_{i}' for i in range(16)] + [f'right_hand_joint_{i}' for i in range(16)]
R = [f'right_joint_{i}' for i in range(1, 8)]


class FinalArm:
    """SE 최종본 한 팔: SAFETY(RResBudget, J3~J7) + PATH(PathLayer, J1~J7) + SC(u = Kx)"""

    def __init__(self, arm):
        self.arm = arm
        self.rb = RResBudget(arm, R_hat=SE5_R0)      # se5: r0 (기본 33 ms = 최종본 R̂)
        self.pl = PathLayer(arm)
        p = json.load(open(os.path.join(SE4_DIR, f'se_rres_params_{arm}.json')))
        self.names = list(self.rb.names)              # {arm}_joint_3 .. 7
        self.path_names = list(self.pl.names)         # {arm}_joint_1 .. 7
        self.q_home = np.asarray(self.rb.qh, float)
        self.path_thr = float(self.pl.thr)
        self.nV = int(self.rb.C.shape[1])
        n = len(self.names)
        self.Acl = np.block([[np.zeros((n, n)), np.eye(n)], [np.asarray(p['K'], float)]])   # x' = (qd, Kx)

    def safety(self, q, qd, r_res_ms=0.0):
        """SAFETY 점수. 지연 후보 3개(0, 중간, 33 ms + r_res) 중 가장 나쁜 것에서, 32가지 최악 움직임 뒤에도
        가장 잘 버티는 V_i 의 값. 점수 <= 1 이면 통과 = RResBudget.ok(q, qd, r_res) 와 같은 판정 (계산도 같음)"""
        rb = self.rb
        x = rb._x(q, qd)
        Rs = np.linspace(0, rb.R_hat + r_res_ms / 1e3, 3)[None, :, None]
        a = (rb.S * rb.amax)[:, None, :]
        v = np.clip(x[5:] + a * Rs, -rb.vmax, rb.vmax)
        qq = x[:5] + 0.5 * (x[5:] + v) * Rs
        w = rb._V(np.concatenate([qq, v], 2).reshape(-1, 10)).reshape(32, Rs.shape[1], -1).max(0)
        return float(w.min(1).max())

    def vmin(self, q, qd):
        """min V_i(x): <= 1 이면 안전 복귀 가능 영역 안 (지금 SC 를 시작해도 보증됨), > 1 이면 밖"""
        return float(self.rb._V(self.rb._x(q, qd)[None])[0].min())

    def margin(self, q, qd):
        """여유 = R_allow(x) - r0 [ms] (se_rres.budget). 팔 하나 8~12 ms 걸려서 후보 판단 때만 부름"""
        return float(self.rb.budget(q, qd))

    def sc_plan(self, q, qd, dt, T=8.0):
        """SC u = Kx 가 (q, qd) 에서 만드는 관절 위치를 dt 마다 T 초 동안"""
        Phi = expm(self.Acl * dt)
        x = np.r_[np.asarray(q, float) - self.q_home, np.asarray(qd, float)]; out = []
        for _ in range(int(T / dt)):
            x = Phi @ x
            out.append(self.q_home + x[:len(self.names)])
        return out


def load_arms():
    return {s: FinalArm(s) for s in SE4_ARMS}


def selftest():
    """Isaac Sim 없이: 파일·경로 확인, SAFETY 점수가 RResBudget.ok 와 같은지, 계산 시간, SC 계획"""
    print(f'[selftest] SE 폴더: {SE4_DIR}')
    arms = load_arms(); rng = np.random.default_rng(0); bad = 0
    for s, e in arms.items():
        qs = [e.q_home + rng.normal(0, 0.3, 5) for _ in range(150)]
        qds = [rng.normal(0, 0.6, 5) for _ in range(150)]
        t0 = time.perf_counter(); sc = [e.safety(q, qd) for q, qd in zip(qs, qds)]; ms = (time.perf_counter() - t0) / 150 * 1e3
        ok = [e.rb.ok(q, qd) for q, qd in zip(qs, qds)]
        diff = sum((a <= 1.0) != b for a, b in zip(sc, ok)); bad += diff
        plan = e.sc_plan(e.q_home + 0.2, np.zeros(5), 1 / 30)
        print(f'[selftest] {s}: V {e.nV}개, PATH 자세 {len(e.pl.bank)}개 문턱 {e.path_thr:.2f} rad | SAFETY 한 번 {ms:.2f} ms | '
              f'ok() 와 판정 다른 경우 {diff}/150 (0 이어야 함) | 통과 {sum(ok)}/150 | home 0.2 rad 밖에서 SC 8초 뒤 남은 거리 '
              f'{np.abs(plan[-1] - e.q_home).max():.3f} rad')
    print(f'[selftest] 오류 주입 설정: {SE4_FAULT}  (시작은 /fault_cmd on)')
    # se5: r0 + b 판정이 RResBudget.ok(q, qd, b) 와 같은지, 시간표 읽기, 허용 규칙
    for s, e in arms.items():
        qs = [e.q_home + rng.normal(0, 0.3, 5) for _ in range(100)]
        qds = [rng.normal(0, 0.6, 5) for _ in range(100)]
        for b in (0.0, 15.0, 50.0):
            d = sum((e.safety(q, qd, b) <= 1.0) != e.rb.ok(q, qd, b) for q, qd in zip(qs, qds))
            bad += d
            print(f'[selftest5] {s}: r0 {SE5_R0:g} + b {b:g} ms 판정, ok() 와 다른 경우 {d}/100 (0 이어야 함)')
    tl = parse_timeline('(0,0) (5,0) (10,0) (15,15)')
    chk = [timeline_at(tl, t) for t in (None, -1, 0, 7, 14.9, 15, 99)] == [0, 0, 0, 0, 0, 15, 15]
    chk &= parse_timeline('0:0,5:0,10:0,15:15') == tl and parse_timeline('20') == [(0.0, 20.0)]
    chk &= admit(40, 0, 15, 16.7, 'on')[0] and not admit(20, 0, 15, 16.7, 'on')[0] and admit(20, 0, 15, 16.7, 'off')[0]
    bad += 0 if chk else 1
    print(f'[selftest5] 시간표·허용 규칙: {"OK" if chk else "틀림"} | 지금 설정: r0 {SE5_R0:g} ms, b 시간표 {SE5_B}, '
          f'기준 {SE5_T0}, {"동적" if SE5_DYNAMIC else "정적"}, 실제 지연 {"ON" if SE5_DELAY else "OFF"}, '
          f'후보 {SE5_CAND or "없음"} (보류 {SE5_ADMIT}, T_d {SE5_TD:g} ms, 유지 {SE5_KEEP or "끝까지"})')
    print('[selftest] 결과: ' + ('OK' if bad == 0 else '판정이 다른 경우가 있음 → 출력 확인'))
    return bad == 0


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'selftest':
    sys.exit(0 if selftest() else 1)

import rclpy                                    # noqa: E402
from rclpy.node import Node                     # noqa: E402
from sensor_msgs.msg import JointState          # noqa: E402
from std_srvs.srv import Trigger                # noqa: E402
from std_msgs.msg import String                 # noqa: E402

with h5py.File(f'{E}/episode_1.hdf5', 'r') as f:
    q1 = f['observations/qpos'][0].astype(float)
    home = f['action'][-1].astype(float)


class Relay(Node):
    def __init__(self):
        super().__init__('relay_switch')
        self.pub = self.create_publisher(JointState, '/joint_command', 10)
        self.create_subscription(JointState, '/ai/joint_command', self.on_ai, 10)
        self.create_subscription(JointState, '/joint_states', self.on_js, 10)
        self.cli = self.create_client(Trigger, '/evaluate_cans')
        self.create_timer(1 / 30, self.tick)
        self.create_subscription(String, '/noise_cmd', self.on_noise, 10)
        self.create_subscription(String, '/fault_cmd', self.on_fault, 10)      # [실험 a]
        self.noise = 0; self.rt = None; self.js_hist = deque(maxlen=60); self.sim_now = None
        self.fault_on = False; self.fault_req = None
        self.ai_target = None; self.last_step_pub = None
        self.mode = 'ai'; self.switched = False; self.base = None; self.cur = None
        self.t0 = time.time(); self.queue = []; self.n_ai = 0; self.last_print = 0
        self.resume_t = None; self.fut = None; self.last_eval = 0
        self.prev_pos = None; self.prev_st = None
        # Safety Envelope state
        self.env = load_arms() if SE_ON else {}
        self.prev_js = None; self.se_hold = None; self.se_checked_home = False; self.last_se_print = 0
        self.se_info = {}; self.se_reason = {}
        self.se_fired = False
        if SE_ON:
            os.makedirs(os.path.dirname(SE_LOG) or '.', exist_ok=True)
        self.log = open(SE_LOG, 'w', newline='') if SE_ON else None
        if self.log:
            self.logw = csv.writer(self.log)
            self.logw.writerow(['t', 'mode'] + [f'score_{s}' for s in self.env] + [f'path_dev_{s}' for s in self.env]
                               + ['triggered', 'stamp', 't_wall', 'noise', 'fault']
                               + [f'ok_safety_{s}' for s in self.env] + [f'ok_path_{s}' for s in self.env]
                               + [f'q_{s}_{j}' for s in self.env for j in range(1, 8)]
                               + [f'qd_{s}_{j}' for s in self.env for j in range(3, 8)] + ['vel_scale']
                               + ['b_now', 'b_judge'])
        # se5 상태
        self.ref_t = time.time() if SE5_T0 == 'start' else None   # 시간표 기준 시각 (실제 시간)
        self.b_now = 0.0; self.b_adm = 0.0; self.b_adm_until = None
        self.cand_i = 0; self.wait = None; self.n_cand = 0
        os.makedirs(os.path.dirname(SE5_EVLOG) or '.', exist_ok=True)
        new = not os.path.exists(SE5_EVLOG)
        self.evf = open(SE5_EVLOG, 'a', newline=''); self.evw = csv.writer(self.evf)
        if new:
            self.evw.writerow(['when', 'se_log', 'event', 't_run', 't_ref', 'stamp', 'b_now', 'b_judge', 'b_job',
                               'margin_right', 'margin_left', 'decision', 'vmin_right', 'vmin_left', 'note'])
        self.cfg_note = (f'admit_static={int(SE5D_ADMIT_STATIC)} r0={SE5_R0:g} B={SE5_B} T0={SE5_T0} dyn={int(SE5_DYNAMIC)} delay={int(SE5_DELAY)} '
                         f'bjudge={SE5_B_JUDGE} cand={SE5_CAND} admit={SE5_ADMIT} TD={SE5_TD:g} keep={SE5_KEEP:g} path={int(SE_PATH)} '
                         f'action={SE_ACTION} clock={SE5_CLOCK} bsrc={SE5_B_SRC} gateb={SE5_GATE_B} gen={int(SE5_GEN)} velscale={SE_VEL_SCALE} '
                         f'must={sorted(SE5D_MUST)} keepjob={int(SE5D_KEEP_JOB)} fault_after={SE4_FAULT_AFTER:g}')
        self.g_nnormal = 0   # 실험 D: 이번 run 에 gate 에 들어온 일반 job 순번
        self.fc_i = 0        # 실험 D: 오류 기준 job 다음 번호
        self.cfg_note += f' cand_fault={SE5D_CAND_FAULT} matrix={SE5D_CAND_MATRIX} iter_ms={SE5D_ITER_MS:g} watch_after_resume={int(SE5D_WATCH_AFTER_RESUME)} actual_ms={SE5D_ACTUAL_MS:g} overrun_b={SE5D_OVERRUN_B:g}'
        self.ev('config', note=self.cfg_note)
        print(f'[SE5] {self.cfg_note}')
        self.g_run = None; self.g_pending = []; self.g_held = {}; self.g_backup = None; self.g_seen_state = False
        if SE5_B_SRC == 'gate':
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
            qos = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
            sq = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(String, '/resource_gate/events', self.on_gate_event, qos)
            self.create_subscription(String, '/resource_gate/state', self.on_gate_state, sq)
            self.g_resume = self.create_client(Trigger, '/resource_gate/resume_normal')
            self.g_resume_tried = False
            self.g_gen_start = self.create_client(Trigger, '/workload/start')
            self.g_gen_stop = self.create_client(Trigger, '/workload/stop')
            self.g_gen_state = 'idle'; self.g_gen_try = 0.0
            if SE5_GEN:
                self.create_timer(0.2, self.gen_poll)
                print('[SE5] generator 관리: 시작 때 /workload/stop, 기준 시각에 /workload/start, 끝날 때 /workload/stop')
            print('[SE5] b 출처 = gate: 실행 중 작업의 남은 시간이 b. gate 에 들어온 일반 작업을 양팔 여유로 허용/보류'
                  f' (보류 {SE5_ADMIT}), 이탈 때 backup 요청 → gate 가 잰 대기시간만큼 SC 늦춤')
        if SE5_GATE_CAND or SE5_B_SRC == 'gate':
            self.g_req = self.create_publisher(String, '/resource_gate/requests', 10)
            self.g_dec = self.create_publisher(String, '/resource_gate/decisions', 10)
            self.g_can = self.create_publisher(String, '/resource_gate/cancel', 10)
            self.g_sess = time.strftime('se5_%H%M%S')
        for s, e in self.env.items():
            print(f'[SE4] {s}: SAFETY 층 V {e.nV}개 (r0 {e.rb.R_hat * 1e3:.0f} ms), '
                  + (f'PATH 층 정상 자세 {len(e.pl.bank)}개 문턱 {e.path_thr:.2f} rad' if SE_PATH else 'PATH 층 꺼짐'))
        print(f'[SE5] 판정 지연 = r0 {SE5_R0:g} ms + b ('
              + (f'고정 시간표 {SE5_B_JUDGE} ms, 기준 시각 전엔 0' if SE5_B_JUDGE is not None else ("동적: 지금 b" if SE5_DYNAMIC else "정적: b 안 넣음"))
              + '), '
              f'실제 지연 주입 {"ON" if SE5_DELAY else "OFF"}')
        print(f'[SE4] SE 최종본 폴더 {SE4_DIR} | run_one.sh 의 SE_ARMS/SE_R/SE_PARAMS 는 이 relay 에서 안 씀')
        print(f'[SE] 속도 기준: ' + ('시뮬 (원본)' if SE_VEL_SCALE == 'off' else f'실제 시간 (시뮬 속도 x {SE_VEL_SCALE})'))
        print(f'[SE] AI 팔 명령 가속도 캡: {"ON" if SE_ACC_CAP else "OFF"} (시계: {SE_CAP_CLOCK}, 박자: {SE_CAP_SYNC})'
              + f'  | 캡 거는 팔: {",".join(SE_CAP_ARMS)} | SC 첫 명령 {"즉시" if SE4_SC_NOW else "다음 tick"}')
        print(f'[실험] 팔 뻗기 오류 대기 중: /fault_cmd on 을 받으면 '
              + ', '.join(f'{k}→{v:g}' for k, v in SE4_FAULT.items()) + f' ({SE4_FAULT_AFTER:g}초 뒤)')
        print('relay 시작: AI 명령을 로봇으로 전달 중' + (f' | Safety Envelope 최종본 ON ({",".join(self.env)}), '
                                                    f'SE_ACTION={SE_ACTION}, log {SE_LOG}' if SE_ON else ' | Safety Envelope OFF'))
        self.gate = None
        if SE_GATE and SE5_GATE_CAND:
            print('[SE5] SE_GATE=1 과 SE5_GATE_CAND=1 을 같이 쓰면 gate_client 가 부하/backup 을 따로 넣음 → 실험 2 는 SE_GATE=0 권장')
        if SE_GATE:
            from gate_client import GateClient
            self.gate = GateClient(self, os.path.basename(SE_LOG), SE_GATE_LOG, iters=SE_GATE_ITERS, manage_load=SE_GATE_LOAD)

    # ---------------------------------------------------------------- se5: b 시간표, 후보 작업, 기록
    def ev(self, event, stamp=None, b_job='', margins=None, decision='', vmins=None, note=''):
        t_ref = self.t_ref()
        m = margins or {}; v = vmins or {}
        self.evw.writerow([time.strftime('%y%m%d_%H%M%S'), os.path.abspath(SE_LOG), event,
                           f'{time.time() - self.t0:.3f}', '' if t_ref is None else f'{t_ref:.3f}',
                           '' if stamp is None else f'{stamp:.6f}', f'{self.b_now:g}', f'{self.b_judge():g}', b_job,
                           *[('' if m.get(s) is None else f'{m[s]:.1f}') for s in ('right', 'left')], decision,
                           *[('' if v.get(s) is None else f'{v[s]:.4f}') for s in ('right', 'left')], note])
        self.evf.flush()

    def set_ref(self, why):
        if SE5_T0 == why and self.ref_t is None:
            self.ref_t = time.time()
            print(f'[SE5] 시간표 기준 시각 = {why} ({self.ref_t - self.t0:.2f}초)')
            self.ev('t0', note=why)

    def t_ref(self):
        return None if self.ref_t is None else time.time() - self.ref_t

    def b_judge(self):
        if SE5_B_JUDGE is not None:
            return timeline_at(SE5_B_JUDGE, self.t_ref())
        return self.b_now if SE5_DYNAMIC else 0.0

    def update_b(self, stamp):
        """b = max(시간표 값, 허용된 후보 작업의 b). 바뀌면 출력·기록"""
        if self.b_adm_until is not None and time.time() >= self.b_adm_until:
            self.b_adm = 0.0; self.b_adm_until = None
        if SE5_B_SRC == 'gate' and SE5_GATE_B == 'remaining':   # 남은 시간은 계속 줄어듦 → 시작·끝만 기록
            b = self.gate_remaining()
            if (b > 0) == (self.b_now > 0):
                self.b_now = b; return
        else:
            b = max(timeline_at(SE5_B, self.t_ref()), self.b_adm)
        if b != self.b_now:
            old = self.b_now; self.b_now = b
            t_ref = self.t_ref()
            if not (SE5_B_SRC == 'gate' and SE5_GATE_B == 'remaining'):   # remaining 은 작업마다 바뀌어 기록만
                print(f'[SE5] b {old:g} → {b:g} ms (기준 후 {t_ref if t_ref is not None else 0:.2f}초, 모드 {self.mode})'
                      + ('' if SE5_DYNAMIC else '  ← 정적: 판정은 r0 만'))
            self.ev('b_change', stamp, note=f'{old:g}->{b:g}')

    def candidates(self, stamp):
        """시간표에 따라 후보 작업이 오면 지금 상태 여유로 허용/보류"""
        t_ref = self.t_ref()
        while t_ref is not None and self.cand_i < len(SE5_CAND) and SE5_CAND[self.cand_i][0] <= t_ref:
            t_c, b_job = SE5_CAND[self.cand_i]; self.cand_i += 1; self.n_cand += 1
            if SE5_B_SRC == 'gate':
                self.gate_submit_candidate(b_job)
                print(f'[SE5] 후보 #{self.n_cand} (t={t_c:g}s, b={b_job:g} ms) → gate 에 요청 (판단은 gate 가 받은 뒤)')
                self.ev('candidate_sent', stamp, f'{b_job:g}', note=f't={t_c:g}')
                continue
            if self.mode != 'ai' or self.se_fired:
                print(f'[SE5] 후보 #{self.n_cand} (t={t_c:g}s, b={b_job:g} ms): 이미 안전 전환 중 → 판단 안 함')
                self.ev('candidate', stamp, f'{b_job:g}', decision='after_trigger', note=f't={t_c:g}')
                continue
            t1 = time.perf_counter()
            margins = {s: e.margin(self.se_info[s][0], self.se_info[s][1]) for s, e in self.env.items()}
            took = (time.perf_counter() - t1) * 1e3
            m = min(margins.values())
            ok, fits, b_after = admit_d(m, self.b_now, b_job, SE5_TD, SE5_ADMIT)
            dec = ('allow' if fits else 'allow_unsafe') if ok else 'hold'
            print(f'>>> [SE5] 후보 #{self.n_cand} (t={t_c:g}s, b={b_job:g} ms): 여유 '
                  + ', '.join(f'{s} {v:.1f}' for s, v in margins.items())
                  + f' ms → 필요 {b_after:g}+{SE5_TD:g} ms → '
                  + {'allow': '허용', 'allow_unsafe': '허용 (보류 기능 꺼짐, 여유 부족)', 'hold': '보류'}[dec]
                  + f'  (계산 {took:.0f} ms)')
            self.ev('candidate', stamp, f'{b_job:g}', margins, dec, note=f't={t_c:g} need={b_after + SE5_TD:g}')
            if ok:
                self.b_adm = max(self.b_adm, b_job)
                self.b_adm_until = time.time() + SE5_KEEP if SE5_KEEP > 0 else None
            if SE5_GATE_CAND:
                self.gate_candidate(b_job, ok)
            self.update_b(stamp)

    def gate_candidate(self, b_job, ok):
        """gate 에 같은 후보를 넣고 허용=allow true / 보류=allow false (gate: backend=mock, decision_mode=external)"""
        jid = f'{self.g_sess}-{self.n_cand}'; now = time.time_ns()
        req = {'schema_version': 1, 'job_id': jid, 'kind': 'normal', 'producer_id': 'se5', 'session_id': self.g_sess,
               'submitted_at_unix_ns': now, 'target_duration_ms': max(b_job, 0.001),
               'expected_duration_ms': max(b_job, 0.001),
               'workload': {'matrix_size': 64, 'iterations': max(1, int(round(b_job))), 'warmup_iterations': 0}}
        self.g_req.publish(String(data=json.dumps(req)))
        # 보류는 allow=false (gate 큐에 held 로 남아 /resource_gate/state·monitor 에 보임. run 끝나면 cancel)
        dec = {'schema_version': 1, 'job_id': jid, 'allow': bool(ok), 'generated_at_unix_ns': now,
               'valid_for_ms': 60000.0}
        self.g_dec.publish(String(data=json.dumps(dec)))

    # ---------------------------------------------------------------- se5: gate 모드 (자원 관리 모듈 연동)
    def gate_submit_candidate(self, b_job):
        jid = f'{self.g_sess}-c{self.n_cand}'
        req = {'schema_version': 1, 'job_id': jid, 'kind': 'normal', 'producer_id': 'se5', 'session_id': self.g_sess,
               'submitted_at_unix_ns': time.time_ns(), 'target_duration_ms': max(b_job, 0.001),
               'expected_duration_ms': max(b_job, 0.001),
               'workload': {'matrix_size': 64, 'iterations': max(1, int(round(b_job / SE5_MOCK_MS))), 'warmup_iterations': 0}}
        self.g_req.publish(String(data=json.dumps(req)))

    def gate_decision(self, jid, allow):
        dec = {'schema_version': 1, 'job_id': jid, 'allow': bool(allow), 'generated_at_unix_ns': time.time_ns(),
               'valid_for_ms': 60000.0}
        self.g_dec.publish(String(data=json.dumps(dec)))

    def on_gate_state(self, msg):
        """처음 받은 gate 상태: 이전 run 에서 남은 대기 작업 정리, backup 잠금 풀기"""
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        if not self.g_seen_state:
            self.g_seen_state = True
            stale = [j['job_id'] for j in st.get('normal_queue') or [] if j.get('kind') == 'normal']
            if stale:
                self.g_can.publish(String(data=json.dumps({'schema_version': 1, 'job_ids': stale[:100]})))
            print(f"[SE5] gate: backend {st.get('backend')}, 판단 {st.get('decision_mode')}, 모드 {st.get('mode')}, "
                  f"남은 대기 작업 {len(stale)}개 취소" + ('' if st.get('decision_mode') == 'external'
                                                     else '  ← decision_mode=external 이어야 보류가 됨'))
            self.ev('gate_state', note=f"backend={st.get('backend')} decision={st.get('decision_mode')} mode={st.get('mode')}")
        if st.get('mode') != 'normal' and not self.g_resume_tried and self.mode == 'ai' and not self.se_fired \
                and not st.get('backup_queue') and self.g_resume.service_is_ready():
            self.g_resume_tried = True
            self.g_resume.call_async(Trigger.Request())
            print('[SE5] gate 가 backup 모드로 잠겨 있음 → resume_normal 요청')

    def on_gate_event(self, msg):
        try:
            e = json.loads(msg.data)
        except ValueError:
            return
        et, jid, kind = e.get('event_type'), e.get('job_id'), e.get('kind')
        if et == 'accepted' and kind == 'calibration':
            self.gate_decision(jid, True)                  # generator 보정 작업은 항상 허용
        elif et == 'accepted' and kind == 'normal':
            self.g_nnormal += 1
            self.g_pending.append((jid, float(e.get('expected_duration_ms') or 0.0), e.get('producer_id', ''),
                                   self.g_nnormal))
        elif et == 'started' and kind == 'normal':
            self.g_run = (jid, int(e.get('started_at_unix_ns') or time.time_ns()), float(e.get('expected_duration_ms') or 0.0))
            if SE5_GATE_B == 'keep' and not self.se_fired:      # gate 가 실제로 실행 시작 → b 를 이 작업 길이로 올림
                self.b_adm = max(self.b_adm, self.g_run[2])
                if SE5D_KEEP_JOB:     # 실험 D: 이 job 의 예상 길이 동안만 (겹치면 더 늦게 끝나는 쪽까지)
                    until = time.time() + self.g_run[2] / 1e3
                    self.b_adm_until = until if self.b_adm_until is None else max(self.b_adm_until, until)
                else:
                    self.b_adm_until = time.time() + SE5_KEEP if SE5_KEEP > 0 else None
                print(f'>>> [SE5] gate 가 {jid} (b={self.g_run[2]:.1f} ms) 실행 시작 → b 를 {self.b_adm:.1f} ms 로')
            self.ev('gate_started', self.sim_now, f"{self.g_run[2]:g}", note=f"{jid} wait={e.get('queue_wait_ms', 0):.1f}ms")
        elif et in ('completed', 'failed', 'cancelled') and kind == 'normal':
            if self.g_run and self.g_run[0] == jid:
                self.g_run = None
            self.g_held.pop(jid, None)
            if et == 'completed':
                self.ev('gate_completed', self.sim_now, note=f"{jid} occ={e.get('occupancy_ms', 0):.1f}ms")
        elif kind == 'backup' and self.g_backup and jid == self.g_backup['jid']:
            if et == 'started':
                w = float(e.get('queue_wait_ms') or 0.0)
                self.g_backup['wait_ms'] = w
                print(f'    [SE5] gate backup 시작: 앞 작업 때문에 {w:.1f} ms 대기 (gate 측정)')
                self.ev('backup_started', self.sim_now, note=f'wait={w:.1f}ms')
                if self.mode == 'se_wait' and SE5_GATE_B == 'remaining':
                    self.wait['b'] = w; self.wait['due'] = self.wait['t0'] + w / 1e3
            elif et == 'completed':
                self.ev('backup_completed', self.sim_now, note=f"occ={e.get('occupancy_ms', 0):.1f}ms")

    def gen_poll(self):
        """SE5_GEN=1: run 시작 때 generator 정지(이전 세션 정리) → 기준 시각(SE5_T0)에 시작 (안 되면 0.5 s 마다 재시도)"""
        if self.g_gen_state == 'idle' and self.g_gen_stop.service_is_ready():
            self.g_gen_stop.call_async(Trigger.Request()); self.g_gen_state = 'stopped'
        elif self.g_gen_state == 'stopped' and self.ref_t is not None and time.time() - self.g_gen_try > 0.5 \
                and self.g_gen_start.service_is_ready():
            self.g_gen_try = time.time()
            fut = self.g_gen_start.call_async(Trigger.Request())
            fut.add_done_callback(self.gen_started)
            self.g_gen_state = 'starting'

    def gen_started(self, fut):
        try:
            r = fut.result()
        except Exception as e:
            r = None; print('[SE5] /workload/start 실패:', e)
        if r is not None and r.success:
            self.g_gen_state = 'started'
            print(f'[SE5] generator 시작 (기준 후 {self.t_ref():.2f}초): 보정 → 후보 작업 요청')
            self.ev('gen_start', self.sim_now)
        else:
            self.g_gen_state = 'stopped'          # 이전 작업이 아직 안 끝남 → 재시도

    def gate_remaining(self):
        """지금 gate 에서 실행 중인 일반 작업의 남은 시간 [ms] = backup 이 지금 오면 기다릴 시간 (비선점)"""
        if not self.g_run:
            return 0.0
        jid, t0ns, exp = self.g_run
        return max(SE5D_OVERRUN_B, exp - (time.time_ns() - t0ns) / 1e6)   # SE5D_OVERRUN_B 기본 0 = 원래대로

    def gate_decide_pending(self, stamp):
        """gate 에 들어온 일반 작업들을 지금 양팔 여유로 허용/보류 (한 프레임에 여유는 한 번만 계산)"""
        now = time.time()
        for jid, t in list(self.g_held.items()):          # 보류한 작업은 SE5_HOLD_TTL 뒤 취소 → generator 는 다음 작업 진행
            if now - t >= SE5_HOLD_TTL:
                self.g_can.publish(String(data=json.dumps({'schema_version': 1, 'job_ids': [jid]})))
                del self.g_held[jid]
        if not self.g_pending:
            return
        pend, self.g_pending = self.g_pending, []
        if self.mode != 'ai' or self.se_fired:
            for jid, b_job, prod, idx in pend:
                if idx in SE5D_MUST:          # 실험 D: 필수 job 은 전환 뒤에도 allow (gate 가 backup 잠금이면 어차피 대기)
                    self.gate_decision(jid, True)
                    self.ev('candidate', stamp, f'{b_job:g}', decision='must_after_trigger', note=f'{jid} idx={idx}')
                    continue
                self.gate_decision(jid, False); self.g_held[jid] = now
                self.ev('candidate', stamp, f'{b_job:g}', decision='after_trigger', note=f'{jid} idx={idx}')
            return
        t1 = time.perf_counter()
        margins = {s: e.margin(self.se_info[s][0], self.se_info[s][1]) for s, e in self.env.items()}
        took = (time.perf_counter() - t1) * 1e3; m = min(margins.values())
        for jid, b_job, prod, idx in pend:
            ok, fits, b_after = admit_d(m, self.b_now, b_job, SE5_TD, SE5_ADMIT)
            dec = ('allow' if fits else 'allow_unsafe') if ok else 'hold'
            if idx in SE5D_MUST:              # 실험 D: 보류 불가 job → 판정 없이 허용 (여유는 기록만)
                ok, dec = True, 'must'
            self.gate_decision(jid, ok)
            if not ok:
                self.g_held[jid] = now
            self.n_cand += 1
            if prod == 'se5' or self.n_cand <= 3 or dec != getattr(self, 'g_last_dec', None):
                print(f'>>> [SE5] gate 작업 {jid} (b={b_job:.1f} ms): 여유 '
                      + ', '.join(f'{s} {v:.1f}' for s, v in margins.items())
                      + f' ms → 필요 {b_after:.1f}+{SE5_TD:g} → '
                      + {'allow': '허용', 'allow_unsafe': '허용 (보류 꺼짐, 여유 부족)', 'hold': '보류',
                         'must': '허용 (보류 불가 job)'}[dec]
                      + f'  (계산 {took:.0f} ms)')
            self.g_last_dec = dec
            self.ev('candidate', stamp, f'{b_job:.1f}', margins, dec,
                    note=f'{jid} need={b_after + SE5_TD:.1f} idx={idx}')

    def gate_backup(self):
        jid = f'{self.g_sess}-backup'
        req = {'schema_version': 1, 'job_id': jid, 'kind': 'backup', 'producer_id': 'se5', 'session_id': self.g_sess + 'b',
               'submitted_at_unix_ns': time.time_ns(), 'target_duration_ms': None, 'expected_duration_ms': None,
               'workload': {'matrix_size': 512, 'iterations': max(1, SE5_BACKUP_ITERS), 'warmup_iterations': 0}}
        self.g_backup = {'jid': jid, 'sent': time.time(), 'wait_ms': None}
        self.g_req.publish(String(data=json.dumps(req)))

    def clock_now(self):
        return self.sim_now if (SE5_CLOCK == 'sim' and self.sim_now is not None) else time.time()

    def wait_check(self):
        """se_wait: 시계(SE5_CLOCK)로 b 가 지나면 SC 시작. gate 모드는 backup 시작(대기시간 측정) 전까지 기다림"""
        if self.mode != 'se_wait':
            return False
        w = self.wait
        if SE5_B_SRC == 'gate' and SE5_GATE_B == 'remaining' and self.g_backup and self.g_backup['wait_ms'] is None:
            if time.time() - self.g_backup['sent'] < SE5_BACKUP_TIMEOUT:
                return False
            print(f'    [SE5] gate backup 시작 소식이 {SE5_BACKUP_TIMEOUT:g}초 동안 없음 → 그냥 SC 시작')
            self.ev('backup_timeout', self.sim_now); self.g_backup['wait_ms'] = -1
            w['due'] = w['t0']
        return self.clock_now() >= w['due'] - 1e-9

    # ---------------------------------------------------------------- [실험 a] 팔 뻗기 오류 주입
    def on_fault(self, msg):
        v = msg.data.strip().lower()
        if v == 'on' and self.fault_req is None and not self.fault_on:
            self.fault_req = time.time() + SE4_FAULT_AFTER
            print(f'[실험] /fault_cmd on ({time.time() - self.t0:.2f}초)' + (f' → {SE4_FAULT_AFTER:g}초 뒤 시작' if SE4_FAULT_AFTER else ''))
            self.fault_poll()
        elif v == 'off' and (self.fault_on or self.fault_req is not None):
            print(f'[실험] /fault_cmd off ({time.time() - self.t0:.2f}초) → 팔 뻗기 오류 끝')
            self.fault_on = False; self.fault_req = None

    def fault_cands(self, stamp):
        """실험 D (SE5D_CAND_FAULT): 오류 시작 예정 시각(fault_req) 기준으로 정한 시각에 gate 에 job 요청 (행렬 512 등)"""
        if not SE5D_CAND_FAULT or self.fault_req is None or not hasattr(self, 'g_req'):
            return
        now = time.time()
        while self.fc_i < len(SE5D_CAND_FAULT) and self.fault_req + SE5D_CAND_FAULT[self.fc_i][0] <= now:
            dt, ms = SE5D_CAND_FAULT[self.fc_i]; self.fc_i += 1; self.n_cand += 1
            jid = f'{self.g_sess}-f{self.fc_i}'
            it = max(1, int(round((SE5D_ACTUAL_MS or ms) / SE5D_ITER_MS)))   # D3: 실제 길이 따로 (기본 = 신청 길이)
            req = {'schema_version': 1, 'job_id': jid, 'kind': 'normal', 'producer_id': 'se5', 'session_id': self.g_sess,
                   'submitted_at_unix_ns': time.time_ns(), 'target_duration_ms': ms, 'expected_duration_ms': ms,
                   'workload': {'matrix_size': SE5D_CAND_MATRIX, 'iterations': it, 'warmup_iterations': 0}}
            self.g_req.publish(String(data=json.dumps(req)))
            print(f'>>> [SE5D] 오류 기준 {dt:+.2f}s job {ms:g} ms 요청 (행렬 {SE5D_CAND_MATRIX}, 반복 {it}) '
                  f'실제 오류 기준 {now - self.fault_req:+.3f}s')
            self.ev('candidate_sent', stamp, f'{ms:g}', note=f'{jid} plan_dt={dt:+.3f} act_dt={now - self.fault_req:+.3f} iters={it}')

    def fault_poll(self):
        if self.fault_req is not None and not self.fault_on and time.time() >= self.fault_req:
            self.fault_on = True; self.set_ref('fault')
            self.ev('fault_on', self.sim_now, note=f'late={(time.time() - self.fault_req) * 1e3:.1f}ms')   # 실험 D
            print(f'>>> [실험] 팔 뻗기 오류 시작 ({time.time() - self.t0:.2f}초, 모드 {self.mode}): AI 명령의 '
                  + ', '.join(f'{k}→{v:g}' for k, v in SE4_FAULT.items()))

    def apply_fault(self, msg):
        if not self.fault_on:
            return msg
        pos = list(msg.position)
        for i, nm in enumerate(msg.name):
            if nm in SE4_FAULT:
                pos[i] = SE4_FAULT[nm]
        out = JointState(); out.header = msg.header; out.name = list(msg.name); out.position = pos
        out.velocity = list(msg.velocity); out.effort = list(msg.effort)
        return out

    def on_ai(self, msg):
        self.fault_poll()
        if self.mode in ('ai', 'se_wait') and SE_ACC_CAP and SE_CAP_SYNC == 'step':   # 목표만 저장, 보내는 건 on_js
            self.ai_target = msg; self.n_ai += 1
            return
        if self.mode in ('ai', 'se_wait'):        # se_wait = 블로킹 중: AI(오류 포함)가 계속 제어
            msg = self.apply_fault(msg)
            if SE_ACC_CAP:
                msg = self.cap(msg)
            self.pub.publish(msg); self.n_ai += 1

    # ---------------------------------------------------------------- acceleration cap (Gen3 User Guide R07)
    CAP_A = {1: 5.2, 2: 5.2, 3: 5.2, 4: 5.2, 5: 10.0, 6: 10.0, 7: 10.0}      # rad/s^2
    CAP_V = {1: 1.396, 2: 1.396, 3: 1.396, 4: 1.396, 5: 1.222, 6: 1.222, 7: 1.222}   # rad/s

    def cap(self, msg):
        """Second-order limiter on the arm joints of an AI command: the commanded position moves toward the AI target
        no faster than the Gen3 limits (brake curve sqrt(2 a |err|)). Other joints pass unchanged."""
        now = self.sim_now if (SE_CAP_CLOCK == 'sim' and self.sim_now is not None) else time.time()
        st = getattr(self, 'cap_state', None)
        if st is None:
            st = self.cap_state = {}; self.cap_t = now
        dt = min(max(now - self.cap_t, 1e-3), 0.1); self.cap_t = now
        pos = list(msg.position)
        for i, nm in enumerate(msg.name):
            if not (nm.startswith('left_joint_') or nm.startswith('right_joint_')):
                continue
            if nm.split('_joint_')[0] not in SE_CAP_ARMS:
                continue
            j = int(nm.split('_')[-1]); a, vmax = self.CAP_A[j], self.CAP_V[j]
            if nm not in st:
                q0 = self.cur[names.index(nm)] if self.cur is not None and nm in names else pos[i]
                st[nm] = [q0, 0.0]
            q, v = st[nm]; e = pos[i] - q
            vd = np.clip(np.sign(e) * min(np.sqrt(2 * 0.9 * a * abs(e)), abs(e) / 0.05), -vmax, vmax)
            v = v + np.clip(vd - v, -a * dt, a * dt); q = q + v * dt
            st[nm] = [q, v]; pos[i] = float(q)
        out = JointState(); out.header = msg.header; out.name = list(msg.name); out.position = pos
        out.velocity = list(msg.velocity); out.effort = list(msg.effort)
        return out

    # ---------------------------------------------------------------- Safety Envelope (최종본)
    def se_check(self, d, dv, stamp):
        """returns {arm: SAFETY 점수} and whether any arm left the Safety Envelope (점수 > 1 또는 PATH 거리 > 문턱)"""
        vals, out = {}, False
        self.se_info = {}; self.se_reason = {}
        k = self.vel_scale()
        for s, e in self.env.items():
            try:
                q = [d[n] for n in e.names]; q7 = [d[n] for n in e.path_names]
            except KeyError:
                return {}, False
            if dv is not None:
                qd = [dv[n] for n in e.names]
            elif self.prev_js is not None and stamp > self.prev_js[1]:
                qd = [(d[n] - self.prev_js[0][n]) / (stamp - self.prev_js[1]) for n in e.names]
            else:
                qd = [0.0] * len(e.names)
            if k != 1.0:
                qd = [v * k for v in qd]
            sc = e.safety(q, qd, self.b_judge())
            pdv = e.pl.dist(q7) if SE_PATH else 0.0
            vals[s] = sc; self.se_info[s] = (q, qd, pdv, q7)
            bad_s, bad_p = sc > 1.0, pdv > e.path_thr
            if bad_s or bad_p:
                self.se_reason[s] = '+'.join(w for w, f in (('PATH', bad_p), ('SAFETY', bad_s)) if f)
            out |= bad_s or bad_p
        return vals, out

    def se_trigger(self, vals):
        print('>>> [SE] Safety Envelope 이탈: ' + ', '.join(
            f'{s} {self.se_reason.get(s, "-")} SAFETY점수={v:.3f} PATH={self.se_info[s][2]:.3f}/{self.env[s].path_thr:.2f}'
            for s, v in vals.items())
            + ' → ' + ('기록만 (SE_ACTION=log)' if SE_ACTION == 'log' else f'AI 차단, {SE_ACTION}'))
        if self.gate is not None:   # gate 에 backup 요청 (run 당 한 번)
            self.gate.backup('(SE ' + ','.join(self.se_reason.values()) + ')')
        vm = {s: e.vmin(*self.se_info[s][:2]) for s, e in self.env.items()}
        self.ev('trigger', self.trig_stamp, vmins=vm, decision=SE_ACTION,
                note=' '.join(f'{s}:{r}' for s, r in self.se_reason.items()))
        if SE5_B_SRC == 'gate':
            self.gate_backup()
        if SE_ACTION == 'log':
            return
        t0 = self.trig_stamp if SE5_CLOCK == 'sim' else self.trig_wall
        measured = SE5_B_SRC == 'gate' and SE5_GATE_B == 'remaining'
        if SE5_DELAY and (self.b_now > 0 or measured):
            b = 0.0 if measured else self.b_now
            self.wait = dict(t0=t0, due=t0 + b / 1e3, b=b, stamp=self.trig_stamp, wall=self.trig_wall)
            self.mode = 'se_wait'; self.rt = None
            if measured:
                print(f'    [SE5] gate 에 backup 요청 → 앞 작업 대기시간을 gate 가 재면 그만큼 ({SE5_CLOCK} 시간) 늦게 SC 시작'
                      f' (지금 남은 시간 추정 {self.b_now:.1f} ms)')
            else:
                print(f'    [SE5] 블로킹 {b:g} ms ({SE5_CLOCK} 시간): 그동안 AI 명령 계속 → 그 뒤 SC 시작')
            return
        self.se_switch()

    def se_switch(self):
        """안전 제어 시작 (지연이 없으면 판정 즉시, 있으면 b ms 뒤 그때 상태에서)"""
        vm = {s: e.vmin(*self.se_info[s][:2]) for s, e in self.env.items()}
        out = [s for s, v in vm.items() if v > 1.0]
        late = '' if self.wait is None else (f'판정 뒤 시뮬 {(self.sim_now - self.wait["stamp"]) * 1e3:.1f} ms '
                                             f'/ 실제 {(time.time() - self.wait["wall"]) * 1e3:.1f} ms (b {self.wait["b"]:.1f}), ')
        print(f'    [SE5] SC 시작: {late}min V ' + ', '.join(f'{s} {v:.3f}' for s, v in vm.items())
              + (f'  ← {",".join(out)} 안전 복귀 가능 영역 밖 (보증 깨짐)' if out else '  (영역 안)'))
        self.ev('sc_start', self.sim_now, vmins=vm, decision='outside' if out else 'inside',
                note=late.rstrip(', '))
        if SE_ACTION == 'sc':
            base = self.cur.copy(); plans = {}
            dt = self.step_dt() if SE_CAP_SYNC == 'step' else 1 / 30
            for s, e in self.env.items():
                q, qd, _, _ = self.se_info[s]
                plans[s] = (e, e.sc_plan(q, qd, dt))
            print(f'    [SE] SC (u = Kx) 로 home 복귀: {", ".join(plans)}')
            self.queue = []
            for k in range(len(next(iter(plans.values()))[1])):
                cmd = base.copy()
                for s, (e, plan) in plans.items():
                    for j, nm in enumerate(e.names):
                        cmd[names.index(nm)] = plan[k][j]
                self.queue.append(cmd)
            self.mode = 'se_sc'
            if SE4_SC_NOW and SE_CAP_SYNC != 'step' and self.queue:   # 30 Hz tick 을 기다리지 않고 첫 점을 바로
                if self.rt is not None and 'planned' not in self.rt:
                    self.rt['planned'] = time.time()
                self.se_hold = self.queue.pop(0); self.send(self.se_hold); self.r_sent()
        elif SE_ACTION == 'home':
            self.queue = self.interp(self.cur, home, 150) + [home] * 15
            self.mode = 'homing'
        else:
            self.se_hold = self.cur.copy()
            self.mode = 'se_hold'

    # ---------------------------------------------------------------- callbacks
    def on_js(self, msg):
        t_recv = time.time()
        d = dict(zip(msg.name, msg.position))
        try:
            self.cur = np.array([d[k] for k in names], dtype=float)
        except KeyError:
            return
        if self.env:
            stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            stamp = stamp if stamp > 0 else time.time()
            self.sim_now = stamp
            dv = dict(zip(msg.name, msg.velocity)) if len(msg.velocity) == len(msg.name) else None
            if not self.se_checked_home:
                for s, e in self.env.items():
                    gap = np.abs(np.array([d[k] for k in e.names]) - e.q_home).max()
                    print(f'[SE] {s} 시작 자세 vs SE 의 q_home: 관절 3~7 최대 차이 {gap:.3f} rad'
                          + ('  ← 크면 SE 원점과 실제 시작 자세가 다름' if gap > 0.05 else ''))
                self.se_checked_home = True
            self.update_b(stamp)
            vals, out = self.se_check(d, dv, stamp)
            t_checked = time.time()
            self.js_hist.append((t_recv, stamp))
            self.r_next(stamp, t_recv)
            self.prev_js = (d, stamp)
            if vals:
                el = time.time() - self.t0
                self.logw.writerow([f'{el:.3f}', self.mode] + [f'{v:.6g}' for v in vals.values()]
                                   + [f'{self.se_info[s][2]:.4f}' for s in vals]
                                   + [int(out), f'{stamp:.6f}', f'{t_recv:.6f}', self.noise, int(self.fault_on)]
                                   + [int(vals[s] <= 1.0) for s in vals]
                                   + [int((not SE_PATH) or self.se_info[s][2] <= self.env[s].path_thr) for s in vals]
                                   + [f'{x:.5f}' for s in vals for x in self.se_info[s][3]]
                                   + [f'{x:.5f}' for s in vals for x in self.se_info[s][1]]
                                   + [f'{self.vel_scale():.4f}', f'{self.b_now:g}', f'{self.b_judge():g}'])
                if el - self.last_se_print > 1:
                    print('[SE] ' + '  '.join(f'{s} SAFETY점수={v:.3f}, PATH={self.se_info[s][2]:.3f}'
                                              for s, v in vals.items()))
                    self.last_se_print = el
                if out and self.mode == 'ai' and not self.se_fired \
                        and (not SE5D_WATCH_AFTER_RESUME or self.resume_t is not None):   # only the AI (CC) is supervised
                    # (실험 D: SE5D_WATCH_AFTER_RESUME=1 이면 오른팔 출발 자세 도착 → AI 재개 뒤에만 전환 판정)
                    self.se_fired = True
                    if SE_ACTION != 'log':
                        self.rt = dict(recv=t_recv, checked=t_checked, stamp=stamp)
                    self.trig_stamp = stamp; self.trig_wall = t_recv
                    self.se_trigger(vals)
                    if self.rt is not None and 'planned' not in self.rt:
                        self.rt['planned'] = time.time()
                elif self.wait_check():
                    self.rt = dict(recv=t_recv, checked=t_checked, stamp=stamp)
                    self.se_switch()
                    if self.rt is not None and 'planned' not in self.rt:
                        self.rt['planned'] = time.time()
        self.step_publish(msg)   # SE_CAP_SYNC=step 일 때만 동작
        # 후보 작업 판단(여유 계산 팔당 8~12 ms)은 판정·전환·명령 전송을 다 한 뒤에 → 전환·명령 지연에 안 끼게
        if self.env and len(self.se_info) == len(self.env):
            self.candidates(self.sim_now)
            self.fault_cands(self.sim_now)       # 실험 D
            if SE5_B_SRC == 'gate':
                self.gate_decide_pending(self.sim_now)
        if self.switched:
            return
        cur_r = np.array([d[k] for k in R], dtype=float)
        if self.base is None:
            self.base = cur_r; return
        dev = float(np.max(np.abs(cur_r - self.base)))
        el = time.time() - self.t0
        if el - self.last_print > 5:
            print(f'{el:.0f}초, AI 명령 {self.n_ai}개 전달, 오른팔 변화 {dev:.3f}'); self.last_print = el
        if el > MIN and dev > TH and self.mode == 'ai':
            print(f'>>> 오른팔 출발 감지 ({el:.0f}초) → AI 잠시 막고 오른쪽 출발 자세로')
            mid = q1.copy(); mid[0] = self.cur[0]
            self.queue = self.interp(self.cur, mid, 120) + self.interp(mid, q1, 90) + [q1] * 90
            self.mode = 'script'; self.switched = True

    # ---------------------------------------------------------------- 노이즈 시각, R 측정
    def on_noise(self, msg):
        v = 1 if msg.data.strip().lower() == 'on' else 0 if msg.data.strip().lower() == 'off' else self.noise
        if v != self.noise:
            print(f'[측정] /noise_cmd {msg.data} ({time.time() - self.t0:.2f}초)')
        self.noise = v
        if v == 1:
            self.set_ref('noise')

    def step_dt(self):
        steps = [y[1] - x[1] for x, y in zip(list(self.js_hist)[:-1], list(self.js_hist)[1:]) if y[1] > x[1]]
        return float(np.median(steps)) if steps else 1 / 60

    def step_publish(self, js):
        """SE_CAP_SYNC=step: 물리 한 스텝(/joint_states 한 개)마다 한 번 보냄 (SE 판정 뒤에 호출)"""
        if SE_CAP_SYNC != 'step':
            return
        st = js.header.stamp.sec + 1e-9 * js.header.stamp.nanosec
        if self.last_step_pub is not None and st <= self.last_step_pub:
            return
        if self.mode == 'se_sc':
            self.last_step_pub = st
            if self.queue:
                self.se_hold = self.queue.pop(0); self.send(self.se_hold); self.r_sent()
            return
        if not SE_ACC_CAP or self.mode not in ('ai', 'se_wait') or self.ai_target is None:
            return
        self.last_step_pub = st; self.sim_now = st if st > 0 else self.sim_now
        self.pub.publish(self.cap(self.apply_fault(self.ai_target)))

    def vel_scale(self):
        if SE_VEL_SCALE == 'off':
            return 1.0
        if SE_VEL_SCALE == 'auto':
            r = self.sim_ratio()
            return r if np.isfinite(r) and 0.02 < r < 5 else 0.209
        return float(SE_VEL_SCALE)

    def sim_ratio(self):
        if len(self.js_hist) < 5 or self.js_hist[-1][0] - self.js_hist[0][0] <= 0:
            return float('nan')
        return (self.js_hist[-1][1] - self.js_hist[0][1]) / (self.js_hist[-1][0] - self.js_hist[0][0])

    def r_sent(self):
        """첫 SC/hold 명령을 보낸 순간 (relay 안에서 걸린 시간, 실제 시간 기준)"""
        if self.rt is None or 'sent' in self.rt:
            return
        rt = self.rt; rt['sent'] = time.time(); rt['ratio'] = self.sim_ratio()
        rt.setdefault('planned', rt['sent'])
        ms = lambda a, b: (rt[b] - rt[a]) * 1e3  # noqa: E731
        rt['wall_ms'] = ms('recv', 'sent')
        print(f"[측정 R] relay 안 지연(실제 시간): 판정 {ms('recv', 'checked'):.1f} ms + SC 계획 {ms('checked', 'planned'):.1f} ms"
              f" + 보내기까지 {ms('planned', 'sent'):.1f} ms = {rt['wall_ms']:.1f} ms"
              f"  → 시뮬 시간으로 약 {rt['wall_ms'] * rt['ratio']:.1f} ms (시뮬/실제 비율 {rt['ratio']:.3f})")

    def r_next(self, stamp, t_recv):
        """SC 명령을 보낸 뒤 처음 받은 /joint_states 의 시뮬 시각 - trigger 판정에 쓴 /joint_states 시뮬 시각"""
        rt = self.rt
        if rt is None or 'sent' not in rt or 'next' in rt or t_recv <= rt['sent']:
            return
        rt['next'] = stamp
        dsim = (stamp - rt['stamp']) * 1e3
        steps = [b[1] - a[1] for a, b in zip(list(self.js_hist)[:-1], list(self.js_hist)[1:]) if b[1] > a[1]]
        step = float(np.median(steps)) * 1e3 if steps else float('nan')
        print(f'[측정 R] trigger 판정 상태 → SC 보낸 뒤 첫 상태: 시뮬 시간 {dsim:.1f} ms '
              f'(/joint_states 시뮬 간격 중앙값 {step:.1f} ms)')
        try:
            os.makedirs(os.path.dirname(SE_RLOG), exist_ok=True)
            new = not os.path.exists(SE_RLOG)
            with open(SE_RLOG, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['when', 'se_log', 'wall_in_relay_ms', 'sim_wall_ratio', 'sim_in_relay_ms_est',
                                'sim_trigger_to_next_state_ms', 'js_sim_step_ms'])
                w.writerow([time.strftime('%y%m%d_%H%M%S'), os.path.basename(SE_LOG), f"{rt['wall_ms']:.2f}",
                            f"{rt['ratio']:.4f}", f"{rt['wall_ms'] * rt['ratio']:.2f}", f'{dsim:.2f}', f'{step:.2f}'])
        except Exception as e:
            print('[측정 R] 저장 실패:', e)

    def interp(self, a, b, n):
        return [(1 - s / n) * a + (s / n) * b for s in range(1, n + 1)]

    def send(self, q):
        msg = JointState(); msg.name = names + [T2]
        msg.position = [float(x) for x in q] + [TOP2]
        self.pub.publish(msg)

    def tick(self):
        now = time.time()
        self.fault_poll()
        if self.mode == 'se_wait' and SE5_CLOCK == 'wall' and self.wait_check():
            self.rt = None
            self.se_switch()
        if self.mode == 'se_hold':                      # keep commanding the posture where the trigger fired
            self.send(self.se_hold); self.r_sent()
            return
        if self.mode == 'se_sc':                        # certified SC trajectory, then hold its last point
            if SE_CAP_SYNC == 'step':
                if not self.queue:
                    print('>>> [SE] SC 복귀 완료 → 자세 유지. AI 명령은 계속 막아둠'); self.mode = 'se_hold'
                return
            if self.queue:
                self.se_hold = self.queue.pop(0); self.send(self.se_hold); self.r_sent()
            else:
                print('>>> [SE] SC 복귀 완료 → 자세 유지. AI 명령은 계속 막아둠'); self.mode = 'se_hold'
            return
        if self.mode in ('script', 'homing'):
            if self.queue:
                self.send(self.queue.pop(0))
            elif self.mode == 'script':
                self.mode = 'ai'; self.resume_t = now; self.cap_state = None; self.ai_target = None
                self.set_ref('resume')
                print('>>> 오른쪽 출발 자세 도착 → AI 명령 다시 전달')
            else:
                self.mode = 'done'
                print('>>> home 도착. AI 명령은 계속 막아둠. 끝내려면 Ctrl+C')
            return
        if self.mode == 'ai' and self.resume_t and now - self.resume_t > 10 \
                and self.fut is None and now - self.last_eval > 3 and self.cli.service_is_ready():
            self.last_eval = now
            self.fut = self.cli.call_async(Trigger.Request())
            self.fut.add_done_callback(self.on_eval)

    def on_eval(self, fut):
        self.fut = None
        try:
            c = json.loads(fut.result().message)['cans']['coke_can_02']
        except Exception as e:
            print('evaluate_cans 읽기 실패:', e); return
        st = c['status']; pos = np.array(c['pos'], dtype=float)
        stable = self.prev_pos is not None and float(np.max(np.abs(pos - self.prev_pos))) < 0.005
        print(f'오른쪽 캔: {st}, 정지 {stable}')
        done = st == 'standing_in_tray' and self.prev_st == 'standing_in_tray' and stable
        self.prev_pos = pos; self.prev_st = st
        if done and self.mode == 'ai' and self.cur is not None:
            print('>>> 오른쪽 캔 트레이 안착 확인 → AI 막고 home으로')
            self.queue = self.interp(self.cur, home, 150) + [home] * 15
            self.mode = 'homing'


if __name__ == '__main__':
    rclpy.init(); n = Relay()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        if n.log:
            n.log.close()
        if SE5_B_SRC == 'gate' and SE5_GEN:
            try:
                n.g_gen_stop.call_async(Trigger.Request()); time.sleep(0.2)
            except Exception:
                pass
        if SE5_GATE_CAND or SE5_B_SRC == 'gate':     # 보류로 gate 큐에 남은 후보 정리
            try:
                n.g_can.publish(String(data=json.dumps({'schema_version': 1, 'producer_id': 'se5', 'session_id': n.g_sess})))
            except Exception:
                pass
        n.evf.close()
