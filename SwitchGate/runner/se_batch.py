#!/usr/bin/env python3
"""run_one.sh 를 여러 번 자동으로 돌린다 (정상 N번 + 노이즈 N번).

  python3 se_batch.py --clean 30 --noise 30 --out <log_dir>/se_test/main
  python3 se_batch.py --clean 0 --noise 3 --action sc --out <log_dir>/se_test/rtest      # R 측정

- 매 run: (노이즈 off) → run_one.sh 실행 (SE_LOG, SE_ACTION, SE_VEL_SCALE 를 넘김)
- 노이즈 run: relay 가 "오른쪽 출발 자세 도착" 을 찍으면 /noise_cmd on
- 끝: relay 가 "home 도착" / "SC 복귀 완료" 를 찍고 몇 초 뒤, 또는 --timeout 초가 지나면 프로세스 묶음을 끔
- run 마다 터미널 출력은 <out>/<clean|noise>/<이름>.txt, SE 로그는 <이름>.csv
  txt 맨 앞 숫자 = run 시작 후 그 줄을 받은 시각 [s] (줄을 받는 즉시 찍음. 11/23 전 버전은 줄이 몰려 오면 늦게 찍힐 수 있었음)
- 끝나면 se_summary.py 로 표를 출력 (SE_GATE=1 이면 gate_compare.py 표도)
Ctrl+C 로 언제든 멈출 수 있음 (지금 run 은 정리하고 끝남).
"""
import argparse
import os
import queue
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ARRIVE = '오른쪽 출발 자세 도착'
DONE = ('home 도착', 'SC 복귀 완료')


def noise(cmd, state, wait=True):
    p = subprocess.Popen(cmd + [f"{{data: '{state}'}}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if wait:
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
    return p


def stop(proc):
    if proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def reader(stream, q):
    """출력 줄을 받는 즉시 (받은 시각, 줄) 로 넘김. 줄이 몰려 와도 시각이 밀리지 않음"""
    try:
        for line in iter(stream.readline, ''):
            q.put((time.time(), line))
    except (ValueError, OSError):
        pass
    q.put((time.time(), None))


def leftovers():
    out = subprocess.run(['pgrep', '-af', 'evaluation.py|relay_switch'], capture_output=True, text=True).stdout.strip()
    return [l for l in out.splitlines() if 'pgrep' not in l and 'se_batch' not in l]


def run_one(a, kind, name, noise_cmd):
    folder = os.path.join(a.out, kind); os.makedirs(folder, exist_ok=True)
    log_csv = os.path.join(folder, f'{name}.csv'); log_txt = os.path.join(folder, f'{name}.txt')
    env = dict(os.environ, SE_LOG=log_csv, SE_ACTION=a.action, PYTHONUNBUFFERED='1')
    if a.vel:
        env['SE_VEL_SCALE'] = a.vel
    noise(noise_cmd, 'off')
    t0 = time.time(); arrived = None; noise_on = None; done = None; reason = 'timeout'
    proc = subprocess.Popen(['bash', a.run_one], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=env, start_new_session=True, text=True, bufsize=1)
    lines = queue.Queue()
    threading.Thread(target=reader, args=(proc.stdout, lines), daemon=True).start()
    with open(log_txt, 'w') as ftxt:
        def write(t_line, line):
            ftxt.write(f'{t_line - t0:8.2f} | {line}'); ftxt.flush()
        try:
            while True:
                now = time.time()
                if now - t0 > a.timeout:
                    break
                if done is not None and now - done > a.after_done:
                    reason = 'done'; break
                if noise_on is not None and a.noise_len > 0 and now - t0 - noise_on > a.noise_len:
                    reason = f'노이즈 {a.noise_len:.0f}s 뒤 종료'; break
                if proc.poll() is not None and lines.empty():
                    reason = 'exited'; break
                try:
                    t_line, line = lines.get(timeout=0.2)
                except queue.Empty:
                    continue
                if line is None:   # 출력이 닫힘 (프로세스 끝)
                    time.sleep(0.2); continue
                write(t_line, line)
                if ARRIVE in line and arrived is None:
                    arrived = t_line - t0
                    if kind == 'noise':
                        noise(noise_cmd, 'on', wait=False); noise_on = time.time() - t0
                        ftxt.write(f'{noise_on:8.2f} | [batch] /noise_cmd on\n')
                if any(k in line for k in DONE) and done is None:
                    done = t_line
        finally:
            stop(proc)
            noise(noise_cmd, 'off')
            end = time.time() + 1.0   # 끄는 동안 나온 마지막 줄까지 기록
            while time.time() < end:
                try:
                    t_line, line = lines.get(timeout=0.1)
                except queue.Empty:
                    continue
                if line is None:
                    break
                write(t_line, line)
    left = leftovers()
    if left:
        subprocess.run(['pkill', '-9', '-f', 'evaluation.py'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(['pkill', '-9', '-f', 'relay_switch'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f'  {name}: {reason} ({time.time() - t0:.0f}s), 오른팔 출발자세 도착 {"%.0fs" % arrived if arrived else "X"}'
          + (f', 노이즈 on {noise_on:.0f}s' if noise_on else '') + (f'  (남은 프로세스 강제 종료: {len(left)}개)' if left else ''),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean', type=int, default=0); ap.add_argument('--noise', type=int, default=0)
    ap.add_argument('--out', default=None, help='기본 <log_dir>/se_test/main')
    ap.add_argument('--action', default='log', help='log (기본, 개입 없음) / sc')
    ap.add_argument('--vel', default='auto', help="SE_VEL_SCALE 값 (기본 auto, 'off' 면 원본)")
    ap.add_argument('--timeout', type=float, default=360, help='run 하나 최대 시간 [s, 실제]')
    ap.add_argument('--after_done', type=float, default=5, help='home 도착/SC 완료 뒤 기다릴 시간 [s]')
    ap.add_argument('--noise_len', type=float, default=90, help='노이즈 run 은 노이즈 켠 뒤 이만큼 [s, 실제] 보고 끝냄 (0 = 끝까지)')
    ap.add_argument('--run_one', default=os.path.join(HERE, 'run_one_se5d.sh'))
    ap.add_argument('--start', type=int, default=1, help='이름 번호 시작 (이어서 돌릴 때)')
    ap.add_argument('--noise_cmd', default='ros2 topic pub -t 3 /noise_cmd std_msgs/msg/String')
    a = ap.parse_args()
    if a.out is None:
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
        from paths import get as sg_path
        a.out = os.path.join(sg_path('log_dir'), 'se_test', 'main')
    a.out = os.path.expanduser(a.out)
    noise_cmd = a.noise_cmd.split()
    if a.vel == 'off':
        a.vel = ''
    left = leftovers()
    if left:
        sys.exit('이미 돌고 있는 evaluation.py / relay 가 있어요. 먼저 끄고 다시 실행하세요:\n  ' + '\n  '.join(left))
    cl = [('clean', f'c{i:03d}') for i in range(a.start, a.start + a.clean)]
    nz = [('noise', f'n{i:03d}') for i in range(a.start, a.start + a.noise)]
    plan = []
    for i in range(max(len(cl), len(nz))):                # 정상/노이즈 번갈아 (시간에 따른 변화가 한쪽에 몰리지 않게)
        plan += cl[i:i + 1] + nz[i:i + 1]
    print(f'[batch] {len(plan)}개 run (정상 {a.clean}, 노이즈 {a.noise}), SE_ACTION={a.action}, '
          f'SE_VEL_SCALE={a.vel or "off"}, timeout {a.timeout:.0f}s, 결과 {a.out}', flush=True)
    t_all = time.time()
    try:
        for k, (kind, name) in enumerate(plan, 1):
            print(f'[batch] {k}/{len(plan)} {kind} {name}  (경과 {(time.time() - t_all) / 60:.0f}분)', flush=True)
            run_one(a, kind, name, noise_cmd)
            time.sleep(3)
    except KeyboardInterrupt:
        print('\n[batch] Ctrl+C: 멈춤', flush=True)
    args = [sys.executable, os.path.join(HERE, 'se_summary.py')]
    for kind in ('clean', 'noise'):
        if os.path.isdir(os.path.join(a.out, kind)):
            args += [f'--{kind}', os.path.join(a.out, kind)]
    subprocess.run(args)
    gc = os.path.join(HERE, 'gate_compare.py')
    if os.environ.get('SE_GATE') == '1' and os.path.exists(gc):
        subprocess.run([sys.executable, gc, a.out])


if __name__ == '__main__':
    main()
