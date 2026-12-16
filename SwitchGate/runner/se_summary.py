#!/usr/bin/env python3
"""relay 의 se_log csv 여러 개를 모아서 오검출률 / 검출률 표를 만든다 (읽기만 함).

  python3 se_summary.py --clean <log_dir>/se_test/clean --noise <log_dir>/se_test/noise [--params <se_v_params>]

- 판정은 relay 가 'ai' 모드였던 행만 봄 (relay 는 그때만 감시함).
- '오른팔 AI 구간 시작' = 'script' 모드가 끝나고 다시 'ai' 가 된 첫 행 (= "오른쪽 출발 자세 도착 → AI 명령 다시 전달").
- 노이즈 시작 = noise 열이 처음 1 이 된 행 (relay_switch_se3_t.py 로그). 없으면 오른팔 AI 구간 시작으로 대신함.
- 작업 성공(오른쪽 캔) = 로그에 'homing' 또는 'done' 모드가 있음 (relay 가 evaluate_cans 로 트레이 안착을 확인했을 때만 감).
"""
import argparse
import csv
import glob
import json
import math
import os
import sys


def interval(k, n):
    """95% 구간 (Clopper-Pearson, scipy 없으면 Wilson)"""
    if n == 0:
        return float('nan'), float('nan')
    try:
        from scipy.stats import beta
        lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
        hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
        return lo, hi
    except ImportError:
        z, p = 1.96, k / n
        c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return max(0.0, c - h), min(1.0, c + h)


def one(path, thr):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    sk = [k for k in rows[0] if k.startswith('score_')][0]; pk = [k for k in rows[0] if k.startswith('path_dev_')][0]
    r = dict(file=os.path.basename(path), n=len(rows))
    t = [float(x['t']) for x in rows]; mode = [x['mode'] for x in rows]
    r['success'] = any(m in ('homing', 'done') for m in mode)
    r['right_ai'] = next((t[i] for i in range(1, len(rows)) if mode[i] == 'ai' and 'script' in mode[:i]), None)
    r['noise_on'] = next((t[i] for i, x in enumerate(rows) if x.get('noise') == '1'), None)
    ai = [i for i in range(len(rows)) if mode[i] == 'ai']
    trig = [i for i in ai if rows[i]['triggered'] == '1']
    r['max_score'] = max((float(rows[i][sk]) for i in ai), default=float('nan'))
    r['max_dev'] = max((float(rows[i][pk]) for i in ai), default=float('nan'))
    r['trig_t'] = [t[i] for i in trig]
    r['path_t'] = [t[i] for i in ai if float(rows[i][pk]) > thr]          # PATH 만 봤을 때 걸린 시각
    r['safe_t'] = [t[i] for i in ai if float(rows[i][sk]) > 1.0]          # SAFETY 만 봤을 때 걸린 시각
    r['first'] = None
    if trig:
        i = trig[0]; s, d = float(rows[i][sk]), float(rows[i][pk])
        why = '+'.join(w for w, f in (('PATH', d > thr), ('SAFETY', s > 1.0)) if f)
        r['first'] = (t[i], why, s, d)
    r['sc_mode'] = any(m in ('se_sc', 'se_hold') for m in mode)
    return r


def load(folder, thr):
    fs = sorted(glob.glob(os.path.join(os.path.expanduser(folder), '*.csv')))
    return [x for x in (one(f, thr) for f in fs) if x]


def show_clean(runs):
    print(f'\n=== 정상 (노이즈 없음) {len(runs)}개 ===')
    for r in runs:
        f = r['first']
        print(f"  {r['file']:<32} 성공 {'O' if r['success'] else 'X'}  최대 score {r['max_score']:.3f}  최대 path_dev {r['max_dev']:.3f}  "
              + (f"trigger {len(r['trig_t'])}행, 첫 {f[0]:.1f}s {f[1]} (score {f[2]:.3f}, dev {f[3]:.3f})" if f else 'trigger 없음'))
    ok = [r for r in runs if r['success']]
    for name, grp in (('작업 성공한 run 기준', ok), ('전체 run 기준', runs)):
        for lab, key in (('PATH+SAFETY', 'trig_t'), ('PATH만', 'path_t'), ('SAFETY만', 'safe_t')):
            k = sum(1 for r in grp if r[key]); lo, hi = interval(k, len(grp))
            print(f'  ==> 오검출률 [{lab}] ({name}): {k}/{len(grp)}'
                  + (f' = {k / len(grp) * 100:.1f}%  (95% 구간 {lo * 100:.1f}~{hi * 100:.1f}%)' if grp else ''))
    bad = [r['file'] for r in runs if not r['success']]
    if bad:
        print(f'  작업 실패한 정상 run {len(bad)}개 (영상으로 정상/오작동 따로 판단): ' + ', '.join(bad))


def show_noise(runs):
    print(f'\n=== 노이즈 {len(runs)}개 ===')
    det, pre, lat, safe = 0, 0, [], 0
    det_p = 0
    for r in runs:
        t0 = r['noise_on'] if r['noise_on'] is not None else r['right_ai']
        src = '노이즈 켠 시각' if r['noise_on'] is not None else '오른팔 AI 시작(대신)'
        after = [t for t in r['trig_t'] if t0 is not None and t >= t0]
        before = [t for t in r['trig_t'] if t0 is None or t < t0]
        f = r['first']
        if after:
            det += 1; lat.append(after[0] - t0)
        if any(t0 is not None and t >= t0 for t in r['path_t']):
            det_p += 1
        if before:
            pre += 1
        if f and f[2] <= 1.0:
            safe += 1
        print(f"  {r['file']:<32} 기준 {src} {t0 if t0 is None else round(t0, 1)}s  "
              + (f'검출 O, {after[0] - t0:.2f}s 뒤' if after else '검출 X')
              + (f'  | 노이즈 전 trigger {len(before)}행 (첫 {before[0]:.1f}s)' if before else '')
              + (f'  | 첫 trigger {f[1]} score {f[2]:.3f}' if f else ''))
    n = len(runs)
    if n:
        lo, hi = interval(det, n)
        print(f'  ==> 검출률 [PATH+SAFETY]: {det}/{n} = {det / n * 100:.1f}%  (95% 구간 {lo * 100:.1f}~{hi * 100:.1f}%)')
        lo, hi = interval(det_p, n)
        print(f'  ==> 검출률 [PATH만]: {det_p}/{n} = {det_p / n * 100:.1f}%  (95% 구간 {lo * 100:.1f}~{hi * 100:.1f}%)')
        if lat:
            lat.sort()
            print(f'  ==> 검출까지 걸린 시간(실제 시간): 중앙값 {lat[len(lat) // 2]:.2f}s, 최대 {lat[-1]:.2f}s')
        print(f'  ==> 첫 trigger 순간 score <= 1 (SC 복귀 보장 영역 안): {safe}/{sum(1 for r in runs if r["first"])}')
        if pre:
            print(f'  !! 노이즈 켜기 전에 trigger 된 run {pre}개 → 이건 오검출로 따로 봐야 함')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean'); ap.add_argument('--noise')
    ap.add_argument('--params', default=None, help='기본: config/paths.yaml 의 se_v_params')
    a = ap.parse_args()
    if a.params is None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'common'))
        from paths import get as sg_path
        a.params = sg_path('se_v_params', default='')
    try:
        thr = float(json.load(open(a.params))['arms']['right']['path']['thr'])
    except Exception:
        thr = 0.5997
    print(f'PATH 문턱 {thr:.4f} rad, SAFETY 문턱 score 1.0')
    if a.clean:
        show_clean(load(a.clean, thr))
    if a.noise:
        show_noise(load(a.noise, thr))
