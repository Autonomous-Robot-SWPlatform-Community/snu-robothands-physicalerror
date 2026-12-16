"""relay(SE) ↔ resource_admission_gate 연결. relay_switch_se3_t.py 가 SE_GATE=1 일 때 사용한다.

- run 시작: (SE_GATE_LOAD=1 이면 generator 정지 →) gate resume_normal (→ generator 다시 시작)
  · 이전 run 의 backup 때문에 gate 가 backup_latched 로 남아 있으면 일반 작업(부하)이 막혀 있으므로 풀어준다.
  · generator 를 다시 시작하면 매 run 같은 조건(보정 → 주기적 부하)으로 시작한다.
- SE 이탈: gate 에 kind=backup 요청 1개 (run 당 한 번). SC 계산을 대신하는 GPU 작업.
- gate 이벤트로 "요청 → 접수 → 시작 → 완료" 시각을 재서 출력하고 CSV 에 남긴다.
  시각은 gate 이벤트의 at_unix_ns 기준(같은 PC 의 실제 시간)이라 이벤트가 100 ms 마다 몰려 와도 정확하다.
- backup 이 끝나면 이 run 에서 끝난 부하 작업(kind=normal) 길이(중앙/최대)도 출력한다 (backup 대기의 상한).
"""
import csv
import json
import os
import time
import uuid

from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger

TERMINAL = ('completed', 'failed', 'rejected', 'duplicate', 'cancelled')


class GateClient:
    def __init__(self, node, run_name, log_csv, size=512, iters=20, manage_load=False):
        self.node, self.run, self.log_csv = node, run_name, os.path.expanduser(log_csv)
        self.size, self.iters, self.manage_load = int(size), int(iters), manage_load
        rel = QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = node.create_publisher(String, '/resource_gate/requests', rel)
        node.create_subscription(String, '/resource_gate/events', self._on_event, rel)
        self.cli = {'stop': node.create_client(Trigger, '/workload/stop'),
                    'resume': node.create_client(Trigger, '/resource_gate/resume_normal'),
                    'start': node.create_client(Trigger, '/workload/start')}
        self.job, self.t, self.done = None, {}, False
        self.load_ms = []   # 이 run 에서 끝난 일반(부하) 작업 길이 [ms]. backup 대기의 최댓값 = 이 길이
        self._step, self._tries, self._fut = ('stop' if manage_load else 'resume'), 0, None
        self._timer = node.create_timer(0.5, self._reset_tick)
        print(f'[GATE] 연결: backup = {size}x{size} 행렬곱 {iters}회, run 시작 때 '
              + ('generator 정지 → gate resume → generator 시작' if manage_load else 'gate resume') + f', 기록 {self.log_csv}',
              flush=True)

    # ------------------------------------------------------------ run 시작 정리 (타이머로 한 단계씩, 막히지 않게)
    def _reset_tick(self):
        if self._fut is not None and not self._fut.done():
            return
        if self._step == 'done':
            self._timer.cancel()
            return
        cli = self.cli[self._step]
        if not cli.service_is_ready():
            self._tries += 1
            if self._tries >= 20:   # 10 s
                what = {'stop': 'generator(/workload/stop)', 'resume': 'gate(/resource_gate/resume_normal)',
                        'start': 'generator(/workload/start)'}[self._step]
                print(f'[GATE] {what} 서비스가 없음 → 이 단계 건너뜀 (노드를 켰는지 확인)', flush=True)
                self._next()
            return
        self._fut = cli.call_async(Trigger.Request())
        self._fut.add_done_callback(self._on_reply)

    def _on_reply(self, fut):
        step = self._step
        try:
            r = fut.result()
        except Exception as exc:   # noqa: BLE001
            r = None
            print(f'[GATE] {step} 호출 실패: {exc}', flush=True)
        if r is not None and r.success:
            print({'stop': '[GATE] generator 정지 (남은 부하 작업 취소)', 'resume': '[GATE] gate 일반 모드로 복귀',
                   'start': '[GATE] generator 시작 (보정 후 부하)'}[step], flush=True)
            self._next()
            return
        self._tries += 1
        if self._tries >= 20:
            print(f'[GATE] {step} 가 계속 거절됨: {r.message if r else ""} → 건너뜀', flush=True)
            self._next()

    def _next(self):
        order = ['stop', 'resume', 'start'] if self.manage_load else ['resume']
        i = order.index(self._step) + 1 if self._step in order else len(order)
        self._step = order[i] if i < len(order) else 'done'
        self._tries, self._fut = 0, None

    # ------------------------------------------------------------ SE 이탈 → backup
    def backup(self, note=''):
        if self.job is not None:
            return
        self.job = f'se-backup-{uuid.uuid4().hex[:8]}'
        sent = time.time_ns()
        self.t = {'sent': sent}
        msg = {'schema_version': 1, 'job_id': self.job, 'kind': 'backup', 'producer_id': 'safety_envelope',
               'session_id': self.run, 'submitted_at_unix_ns': sent,
               'workload': {'matrix_size': self.size, 'iterations': self.iters, 'warmup_iterations': 0}}
        self.pub.publish(String(data=json.dumps(msg)))
        print(f'[GATE] backup 요청 보냄 {self.job} {note}', flush=True)

    def _on_event(self, m):
        try:
            e = json.loads(m.data)
        except ValueError:
            return
        if e.get('event_type') == 'completed' and e.get('kind') == 'normal' and not self.done:
            v = e.get('occupancy_ms', e.get('actual_execution_ms'))
            if isinstance(v, (int, float)):
                self.load_ms.append(float(v))
        if self.job is None or e.get('job_id') != self.job or self.done:
            return
        et = e.get('event_type')
        at = e.get('at_unix_ns')
        if isinstance(at, int):
            self.t[et] = at
        ms = (lambda k: (self.t[k] - self.t['sent']) / 1e6 if k in self.t else float('nan'))
        if et == 'started':
            print(f'[GATE] backup 시작: 요청 후 {ms("started"):.1f} ms', flush=True)
        if et not in TERMINAL:
            return
        self.done = True
        qwait, actual = e.get('queue_wait_ms'), e.get('actual_execution_ms')
        if et == 'completed':
            print(f'[GATE] backup 완료: 요청 후 {ms("completed"):.1f} ms '
                  f'(gate 접수 {ms("accepted"):.1f} ms, 대기 {qwait:.1f} ms = 돌던 작업 남은 시간, 실행 {actual:.1f} ms)', flush=True)
        else:
            print(f'[GATE] backup {et}: {e.get("reason") or e.get("error") or ""}', flush=True)
        if self.load_ms:
            s = sorted(self.load_ms)
            print(f'[GATE] 이 run 부하 작업 {len(s)}개: 길이 중앙 {s[len(s) // 2]:.1f} ms, 최대 {s[-1]:.1f} ms '
                  f'(backup 대기는 최대 이 길이까지 생길 수 있음)', flush=True)
        else:
            print('[GATE] 이 run 부하 작업 0개 (부하 없음)', flush=True)
        try:
            os.makedirs(os.path.dirname(self.log_csv) or '.', exist_ok=True)
            new = not os.path.exists(self.log_csv)
            with open(self.log_csv, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['when', 'run', 'job_id', 'outcome', 'accepted_ms', 'started_ms', 'finished_ms',
                                'queue_wait_ms', 'execution_ms', 'reason'])
                f2 = (lambda v: f'{v:.2f}' if isinstance(v, (int, float)) and v == v else '')
                w.writerow([time.strftime('%y%m%d_%H%M%S'), self.run, self.job, et, f2(ms('accepted')), f2(ms('started')),
                            f2(ms(et)), f2(qwait), f2(actual), e.get('reason') or e.get('error') or ''])
        except OSError as exc:
            print(f'[GATE] 기록 실패: {exc}', flush=True)
