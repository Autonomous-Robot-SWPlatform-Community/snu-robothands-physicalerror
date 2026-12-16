#!/usr/bin/env python3
"""[SwitchGate] 경로는 config/paths.yaml 에서, 결과는 --out 폴더 (기본 <results_dir>/worksets) 에 쌓임. 쓰지 않던 iter_ms_old() 삭제
[allow30 v2 12/08 02:50] T7~T31 을 job 3개 세트로 바꿈 (gen2.py, sets_v2.tsv; 허용률 높이기). 원래 T7~T31 은 sets_v1.tsv (실행 안 함)
[allow30 12/08] SETS 에 허용 세트 T2~T31 추가 (gen.py, sets.tsv)
[allowjob1 12/08] worksets30 d2ws.py 복사본. 바꾼 것: SETS 를 테스트 세트 T1 하나로
[worksets30 12/08] worksets_div d2ws.py 복사본. 바꾼 것: SETS 를 새 세트 S12~S41 (30개) 로
[worksets_div 12/07 22:40] 그림 폴더 d2ws.py 복사본. 바꾼 것: SETS 를 새 세트 S3~S7 로 (작업 길이·요청 시점 다양화)
[worksets_fig_12072045] 그림용 데이터 수집. 20261207_worksets/d2ws.py 복사본에서 바꾼 것:
  - 캔은 판단하지 않고 기록만: snap_start / snap_pre / snap_end 폴더에 사진·cans.json (분석은 사용자 요청 때)
  - runs.csv 캔 열 = 세 기록이 남았는지(1/0)만
[worksets 12/07] 작업 세트 실행기. d2job130y.py 복사본에서 바꾼 것:
  - 세트: S1 = "-0.02:130,0.08:1200" (a·b 차이), S2 = "-0.02:1500,0.08:1200" (b·c 차이, 첫 job 길게)
  - case: a 정적·보류 off / b 동적·보류 off / c 동적·보류 on (사용자 정의 12/07, 이전 기록의 d 와 같은 설정)
  - 인자: --set S1|S2 --cases b,c --n 목표 유효 횟수 (이미 있는 유효 run 은 셈에 넣음)
  - 무효 run 은 빼고 유효 횟수를 채움 (MAX_TRY 3: 한 자리당 최대 3번)
  - run 끝마다 can_snap.py → can_final.png, cans.json, runs.csv 에 캔 열
  - 결과는 이 폴더 runs.csv 하나에 세트·case 별로 쌓임 → collect.py 로 합계
[j2job_130y] d2job130x.py 복사본: iter_ms 10.08 고정, N_MAIN=1 (a·b 각 1회 추가). 이하 원래 설명
dur12 sweep (2026-12-07): job 1 길이를 35/40/45/49 ms 로 늘려 보기 (오류 −0.5 s 요청). case a·b·c × 길이 4개 × 2회 = 24 run. d12.py 복사본
지연 remaining, c = 보고서 정의 보류 (SE5D_ADMIT_STATIC=0), SE5_HOLD_TTL 0.001 (지금 설정), d 안 돌림.
밤새 배치 overnight.py 복사본 + 다음 변경: job 길이별 phase(j1, j2), 정적 case 오류 전 판정도 오검출로 무효, 허용인데 gate 실행 안 됨 → 무효.
    nohup python3 -u d12.py > d12.out 2>&1 &
"""
import argparse
import csv
import numpy as np
import json
import os
import random
import signal
import subprocess
import threading
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))                 # SwitchGate/runner
SG = os.path.dirname(HERE)                                         # SwitchGate
sys.path.insert(0, os.path.join(SG, 'common'))
from paths import get as sg_path                                   # noqa: E402
RUN_ONE = os.path.join(HERE, 'run_one_se5d.sh')
BATCH = os.path.join(HERE, 'se_batch.py')
COLLECT = os.path.join(HERE, 'collect.py')
MEASURE = os.path.join(SG, 'infra', 'measure_topics.py')
ISAAC_UP = os.path.join(SG, 'infra', 'd4_isaac.sh')
INFRA = os.path.join(SG, 'infra', 'infra.sh')
GATE_LOGGER = os.path.join(SG, 'infra', 'gate_logger.py')
O = None                                                           # 결과 폴더: main() 에서 --out 으로 정함
CASES = {'a': (0, 'off'), 'b': (1, 'off'), 'c': (1, 'on')}
SETS = {
    'T1': '-0.60:20,0.00:1200',  # 테스트 (포함 결정 12/08)
    'T2': '-0.60:15,-0.05:1400',  # b 이탈형
    'T3': '-0.50:15,0.07:1000',  # b 안전형
    'T4': '-0.60:25,-0.04:1400',  # b 이탈형
    'T5': '-0.60:20,0.08:1400',  # b 안전형
    'T6': '-0.55:15,-0.03:1000',  # b 이탈형
    'T7': '-0.70:10,-0.35:10,0.07:1300',  # job3 오류 뒤 (3 job)
    'T8': '-0.50:10,-0.40:15,-0.04:1300',  # job3 오류 전 (3 job)
    'T9': '-0.75:25,-0.35:10,0.05:1500',  # job3 오류 뒤 (3 job)
    'T10': '-0.60:20,-0.35:10,-0.02:1500',  # job3 오류 전 (3 job)
    'T11': '-0.50:15,-0.45:15,0.05:1200',  # job3 오류 뒤 (3 job)
    'T12': '-0.80:25,-0.45:15,-0.03:1200',  # job3 오류 전 (3 job)
    'T13': '-0.50:10,-0.30:10,0.08:1100',  # job3 오류 뒤 (3 job)
    'T14': '-0.55:15,-0.35:10,-0.04:1100',  # job3 오류 전 (3 job)
    'T15': '-0.65:15,-0.45:15,0.08:1200',  # job3 오류 뒤 (3 job)
    'T16': '-0.65:20,-0.40:10,-0.04:1400',  # job3 오류 전 (3 job)
    'T17': '-0.50:10,-0.40:10,0.08:1200',  # job3 오류 뒤 (3 job)
    'T18': '-0.75:25,-0.35:10,-0.03:1100',  # job3 오류 전 (3 job)
    'T19': '-0.60:20,-0.35:10,0.05:1100',  # job3 오류 뒤 (3 job)
    'T20': '-0.65:15,-0.45:15,-0.05:1600',  # job3 오류 전 (3 job)
    'T21': '-0.50:15,-0.45:10,0.07:1600',  # job3 오류 뒤 (3 job)
    'T22': '-0.80:15,-0.45:15,-0.01:1500',  # job3 오류 전 (3 job)
    'T23': '-0.80:15,-0.40:10,0.08:1500',  # job3 오류 뒤 (3 job)
    'T24': '-0.50:10,-0.30:10,-0.05:1300',  # job3 오류 전 (3 job)
    'T25': '-0.75:25,-0.40:10,0.05:1500',  # job3 오류 뒤 (3 job)
    'T26': '-0.70:10,-0.40:15,-0.01:1300',  # job3 오류 전 (3 job)
    'T27': '-0.60:10,-0.45:10,0.06:1300',  # job3 오류 뒤 (3 job)
    'T28': '-0.80:10,-0.45:15,-0.03:1000',  # job3 오류 전 (3 job)
    'T29': '-0.55:10,-0.30:10,0.05:1000',  # job3 오류 뒤 (3 job)
    'T30': '-0.75:25,-0.45:15,-0.01:1600',  # job3 오류 전 (3 job)
    'T31': '-0.50:15,-0.40:10,0.07:1300',  # job3 오류 뒤 (3 job)
}
JOBS = SETS
SNAP = os.path.join(HERE, 'can_snap.py')
N_MAIN = 1
MAX_TRY = 3
MAX_RESTART = 8
RUN_TIMEOUT = 360
ROS = 'source /opt/ros/humble/setup.bash && '
PROG = None                                                         # <O>/progress.log
restarts = 0


def log(s):
    line = f'[{time.strftime("%m-%d %H:%M:%S")}] {s}'
    print(line, flush=True)
    with open(PROG, 'a') as f:
        f.write(line + '\n')


def sh(cmd, timeout=20):
    try:
        return subprocess.run(['bash', '-c', ROS + cmd], capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return ''


def isaac_bad():
    if not subprocess.run(['pgrep', '-f', 'isaacsim/4.5.0/kit/kit'], capture_output=True).stdout:
        return 'Isaac 프로세스 없음'
    if not sh('timeout 8 ros2 topic echo --once /joint_states --field header.stamp.sec'):
        return '/joint_states 안 나옴'
    if '/evaluate_cans' not in sh('timeout 8 ros2 service list'):
        return '/evaluate_cans 서비스 없음'
    return None


def gate_bad():
    if '/resource_admission_gate' not in sh('timeout 8 ros2 node list'):
        return 'gate 노드 없음'
    return None


def fix():
    """상태 확인, 문제 있으면 재시작. 정상이면 True, 더 못 고치면 False"""
    global restarts
    for _ in range(3):
        bi, bg = isaac_bad(), gate_bad()
        if not bi and not bg:
            return True
        if restarts >= MAX_RESTART:
            log(f'재시작 {restarts}번으로 한도 → 멈춤 ({bi or bg})')
            return False
        restarts += 1
        if bi:
            log(f'Isaac 문제: {bi} → H 설정으로 재시작 ({restarts}/{MAX_RESTART})')
            r = subprocess.run(['bash', ISAAC_UP, '1'], capture_output=True, text=True, timeout=900)
            log('  ' + ' | '.join(r.stdout.strip().splitlines()[-4:]) + f' (exit {r.returncode})')
            time.sleep(20)
        if bg or gate_bad():
            log(f'gate 문제: {bg or "gate 노드 없음"} → gate 창 닫고 다시 켬 ({restarts}/{MAX_RESTART})')
            subprocess.run(['tmux', 'kill-window', '-t', '=expD:gate'], capture_output=True)
            time.sleep(3)
            r = subprocess.run(['bash', INFRA, 'gate'], capture_output=True, text=True, timeout=60)
            log('  ' + r.stdout.strip().replace('\n', ' | '))
            time.sleep(10)
    return not isaac_bad() and not gate_bad()


def schedule(st, cases, n):
    """세트 st, case 별로 유효 run 이 n 개가 되도록 남은 자리 (rep 번호는 이어서). 순서는 섞음"""
    out = os.path.join(O, 'runs.csv'); have = {}
    if os.path.exists(out):
        for r in csv.DictReader(open(out)):
            if r['valid'] == '1':
                have[(r['phase'], r['case'])] = max(have.get((r['phase'], r['case']), 0), int(r['rep']))
    rows = [(st, c, str(k)) for c in cases for k in range(have.get((st, c), 0) + 1, n + 1)]
    random.Random(time.time_ns()).shuffle(rows)
    with open(os.path.join(O, 'schedule.csv'), 'a', newline='') as f:
        csv.writer(f).writerows([(time.strftime('%m-%d %H:%M'),) + r for r in rows])
    return rows


def run_result(evlog, se_log):
    """fault_on, sc_start, trigger, candidate, gate_started"""
    out = {}
    if os.path.exists(evlog):
        for r in csv.DictReader(open(evlog)):
            if r['se_log'] == se_log and r['event'] not in out:
                out[r['event']] = r
    return out


def iter_ms():
    return 10.08  # 130y: job 2개면 아래 계산이 틀림(5.00) → 고정. 근거: j2job* 정상 run 의 occ/iters 9.3~10.2


def snap(out):
    """can_snap.py 한 번 → 요약 dict"""
    try:
        r = subprocess.run(['bash', '-c', ROS + f'/usr/bin/python3 {SNAP} --out {out}'], capture_output=True, text=True, timeout=40)
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, 'can_snap.log'), 'w').write(r.stdout + r.stderr)
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:
        log(f'   캔 기록 실패 ({os.path.basename(out)}): {e}')
        return {}


MARKS = [('팔 뻗기 오류 대기 중', 'snap_start'), ('오른팔 출발 감지', 'snap_pre')]   # 시작(무작위 배치 뒤) / 왼손 작업 끝·AI 멈춤 구간


def watch(d, stop):
    """run 로그(noise/n001.txt)를 보다가 표시 줄이 나오면 그 순간 장면 기록"""
    txt = os.path.join(d, 'noise', 'n001.txt'); i = 0
    while not stop.is_set() and i < len(MARKS):
        if os.path.exists(txt) and MARKS[i][0] in open(txt, errors='ignore').read():
            snap(os.path.join(d, MARKS[i][1])); i += 1
            continue
        time.sleep(0.2)


def left_can(d):
    """왼손이 옮긴 캔 = 시작→출발 직전 사이 가장 많이 움직인 캔. 그 캔이 출발 직전·끝에 서 있는지"""
    J = {}
    for k in ('snap_start', 'snap_pre', 'snap_end'):
        p = os.path.join(d, k, 'cans.json')
        if not os.path.exists(p):
            return {}
        J[k] = json.load(open(p))['cans']
    mv = {n: float(np.hypot(*(np.array(J['snap_pre'][n]['pos'][:2]) - np.array(J['snap_start'][n]['pos'][:2])))) for n in J['snap_start']}
    n = max(mv, key=mv.get)
    pre, end = int(bool(J['snap_pre'][n]['standing'])), int(bool(J['snap_end'][n]['standing']))
    res = {'left_can': n, 'left_move_cm': round(mv[n] * 100, 1), 'left_pre_standing': pre, 'left_end_standing': end,
           'left_end_tilt': J['snap_end'][n]['tilt_deg']}
    res['mission'] = ('왼손 안 옮김' if mv[n] < 0.03 else '왼손 놓기 실패' if not pre else '성공' if end else '실패(넘어짐)')
    return res


def one(ph, c, k, tag):
    dyn, adm = CASES[c]
    im = iter_ms()
    log(f'   반복 1회 {im:.2f} ms 고정, 작업 세트 {ph} = {SETS[ph]}')
    d = os.path.join(O, ph, c, f'r{k}{tag}')
    evlog = os.path.join(O, ph, 'events.csv')
    env = dict(os.environ, SE_GATE='0', SE_GATE_LOAD='0', SE_PATH='0', SE5_T0='resume', SE4_FAULT_AFTER='0.7',
               SE4_ARMS='right', SE5D_WATCH_AFTER_RESUME='1', SE5_EVLOG=evlog, SE5_B_SRC='gate', SE5_GEN='0',
               SE5_GATE_B='remaining', SE5_BACKUP_TIMEOUT='8', SE5_HOLD_TTL='0.001', SE5D_KEEP_JOB='1', SE5_DYNAMIC=str(dyn), SE5_ADMIT=adm,
               SE5D_CAND_FAULT=SETS[ph], SE5D_MUST='', SE5D_ITER_MS=f'{im:.3f}', SE5D_CAND_MATRIX='4096',
               SE5D_ADMIT_STATIC='0')
    os.makedirs(d, exist_ok=True)
    mt = subprocess.Popen(['/usr/bin/python3', MEASURE, '--duration', '90', '--out', os.path.join(d, 'measure')],
                          stdout=open(os.path.join(d, 'measure.log'), 'w'), stderr=subprocess.STDOUT)
    note = ''
    stop_w = threading.Event(); tw = threading.Thread(target=watch, args=(d, stop_w), daemon=True); tw.start()
    with open(os.path.join(d, 'batch.log'), 'w') as f:
        p = subprocess.Popen(['bash', '-c', ROS + f'python3 -u {BATCH} --run_one {RUN_ONE} --out {d} '
                              "--clean 0 --noise 1 --action sc --noise_len 25 "
                              "--noise_cmd 'ros2 topic pub -t 3 /fault_cmd std_msgs/msg/String'"],
                             env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            p.wait(timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            note = f'{RUN_TIMEOUT}s 넘음 → 강제 종료'
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    break
                time.sleep(5)
    try:
        mt.wait(timeout=120)
    except subprocess.TimeoutExpired:
        mt.kill()
    se_log = os.path.join(d, 'noise', 'n001.csv')
    stop_w.set(); tw.join(timeout=60)
    snap(os.path.join(d, 'snap_end'))
    can = {k: int(os.path.exists(os.path.join(d, k, 'cans.json'))) for k in ('snap_start', 'snap_pre', 'snap_end')}
    return d, run_result(evlog, se_log), note, can


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, choices=list(SETS))
    ap.add_argument('--cases', default='a,b,c')
    ap.add_argument('--n', type=int, required=True, help='case 별 목표 유효 run 수')
    ap.add_argument('--out', help='결과 폴더 (기본 <results_dir>/worksets)')
    A = ap.parse_args()
    global O, PROG
    O = os.path.abspath(A.out or os.path.join(sg_path('results_dir'), 'worksets'))
    os.makedirs(O, exist_ok=True); PROG = os.path.join(O, 'progress.log')
    cs = A.cases.split(',')
    assert all(c in CASES for c in cs), cs
    rows = schedule(A.set, cs, A.n)
    out = os.path.join(O, 'runs.csv'); new = not os.path.exists(out)
    done = set()
    fo_ = open(out, 'a', newline=''); w = csv.writer(fo_)
    if new:
        w.writerow(['n', 'phase', 'case', 'rep', 'try', 'dir', 'valid', 'vmin_sc', 'result', 'start', 'end', 'note',
                    'snap_start', 'snap_pre', 'snap_end'])
    gl = subprocess.Popen(['/usr/bin/python3', '-u', GATE_LOGGER,
                           '--out', os.path.join(O, 'gate_events.csv')],
                          stdout=open(os.path.join(O, 'gate_logger.log'), 'a'), stderr=subprocess.STDOUT)
    t_all = time.time(); stop = False
    log(f'시작: {len(rows)} 자리, 이미 끝난 것 {len(done)}')
    try:
        for n, (ph, c, k) in enumerate(rows, 1):
            if (ph, c, k) in done:
                continue
            for tr in range(MAX_TRY):
                if not fix():
                    stop = True; break
                tag = '' if tr == 0 else f'_retry{tr}'
                if os.path.exists(os.path.join(O, ph, c, f'r{k}{tag}')):
                    tag += f'_{int(time.time())}'
                st = time.strftime('%H:%M:%S')
                log(f'{n:2d}/{len(rows)} {ph} {c} r{k}{tag} 시작 (경과 {(time.time() - t_all) / 60:.0f}분)')
                d, R, note, can = one(ph, c, k, tag)
                fo, sc, trg, ca, gs = R.get('fault_on'), R.get('sc_start'), R.get('trigger'), R.get('candidate'), R.get('gate_started')
                why = note
                if not why and fo is None:
                    why = '오류 안 들어감(fault_on 없음)'
                elif not why and sc is None:
                    why = 'SC 시작 기록 없음'
                elif not why and float(sc['t_run']) < float(fo['t_run']):
                    why = '오류 전 오검출 (SC 가 오류 전)'
                elif not why and CASES[c][0] == 0 and trg is not None and float(trg['t_run']) < float(fo['t_run']):
                    why = '오류 전 오검출 (정적 판정이 오류 전)'
                elif not why and ca is None:
                    why = 'job 판단 기록 없음'
                elif not why and ca['decision'].startswith('allow') and gs is None:
                    why = '허용했는데 gate 실행 안 됨'
                valid = not why
                v = float(sc['vmin_right']) if sc and sc['vmin_right'] else None
                res = ('실패' if v > 1 else '성공') if valid else '무효'
                note = why
                w.writerow([n, ph, c, k, tr, os.path.relpath(d, O), int(valid), '' if v is None else f'{v:.4f}', res,
                            st, time.strftime('%H:%M:%S'), note,
                            *[can.get(x, 0) for x in ('snap_start', 'snap_pre', 'snap_end')]]); fo_.flush()
                log(f'   → {res}' + (f' (min V {v:.3f})' if v is not None else '') + (f' {note}' if note else '')
                    + f'  캔 기록 시작/출발 직전/끝 = {can.get("snap_start", 0)}/{can.get("snap_pre", 0)}/{can.get("snap_end", 0)}')
                if valid:
                    break
            else:
                log(f'   {ph} {c} r{k}: {MAX_TRY}번 모두 무효 → 이 자리는 비워 두고 다음으로')
            if stop:
                break
    finally:
        gl.terminate()
    log(('멈춤' if stop else '전부 끝') + f' (재시작 {restarts}번) → collect.py')
    r = subprocess.run([sys.executable, COLLECT, '--out', O], capture_output=True, text=True)
    log('SUMMARY.md 작성' + ('' if r.returncode == 0 else f' 실패: {r.stderr[-300:]}'))
    return 1 if stop else 0


if __name__ == '__main__':
    sys.exit(main())
