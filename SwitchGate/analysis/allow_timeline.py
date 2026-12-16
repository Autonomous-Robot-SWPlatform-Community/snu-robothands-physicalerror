#!/usr/bin/env python3
"""오류 기준 시각별 '허용 가능한 job 길이' 분포 (2026-12-08). 유효 run 전부의 SE 로그 프레임에서 R_allow 재계산
허용 길이 = R_allow - 33 (r0) - 16.7 (TD). 결과: allow_timeline.csv (20 ms 구간별 분위수), c 전환 시각 분포"""
import csv, os, sys, numpy as np
SG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SG, 'relay', 'se_final')); sys.path.insert(0, os.path.join(SG, 'common'))
from paths import get as sg_path   # noqa: E402
from se_rres import RResBudget
rb = RResBudget('right', R_hat=33.0)
E = sg_path('results_dir')
DIRS = ['20261207_worksets_fig_12072045', '20261207_worksets_div', '20261207_hold20']
pts, trig = [], {'a': [], 'b': [], 'c': []}
for D in DIRS:
    D = os.path.join(E, D); cache = {}
    for r in csv.DictReader(open(os.path.join(D, 'runs.csv'))):
        if r['valid'] != '1': continue
        ph = r['phase']
        cache.setdefault(ph, list(csv.DictReader(open(os.path.join(D, ph, 'events.csv')))))
        se = os.path.join(D, r['dir'], 'noise', 'n001.csv')
        ev = [e for e in cache[ph] if e['se_log'] == se]
        fo = next(e for e in ev if e['event'] == 'fault_on'); st0 = float(fo['stamp']) if fo['stamp'] else None
        tg = next((e for e in ev if e['event'] == 'trigger'), None)
        trig[r['case']].append((float(tg['t_ref']) - float(fo['t_ref'])) * 1e3)
        # 프레임 시각: n001 의 t 열 (relay 시각) vs fault t_ref 기준을 맞추려고 fault 프레임 = fault 열이 처음 1 인 프레임
        F = list(csv.DictReader(open(se)))
        i0 = next(i for i, f in enumerate(F) if f['fault'] == '1')
        t0 = float(F[i0]['t'])
        for f in F:
            t = (float(f['t']) - t0) * 1e3
            if t < -800 or t > 600 or f['mode'] != 'ai': continue
            q = [float(f[f'q_right_{j}']) for j in range(3, 8)]; qd = [float(f[f'qd_right_{j}']) for j in range(3, 8)]
            pts.append((t, rb.allow(q, qd) - 33 - 16.7, r['case'], r['dir']))
P = np.array([(p[0], p[1]) for p in pts])
rows = []
for lo in range(-800, 600, 20):
    m = (P[:, 0] >= lo) & (P[:, 0] < lo + 20)
    if m.sum() < 5: continue
    a = P[m, 1]; rows.append(dict(t_ms=lo, n=int(m.sum()), p5=round(np.percentile(a, 5), 1), p50=round(np.median(a), 1), p95=round(np.percentile(a, 95), 1), min=round(a.min(), 1), max=round(a.max(), 1)))
w = csv.DictWriter(open('allow_timeline.csv', 'w', newline=''), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    if r['t_ms'] % 100 == 0 or -100 <= r['t_ms'] <= 300: print(r)
for c, v in trig.items(): print('trigger', c, len(v), np.round(np.percentile(v, [0, 10, 50]), 0))
np.save('allow_pts.npy', P)
print('\n시각 구간별: 허용 길이 >= L 인 프레임 비율 (= c 가 L ms job 을 허용할 확률, 추정)')
for lo, hi in ((-800, -500), (-500, -200), (-200, 0), (0, 60), (60, 120), (120, 180), (180, 240)):
    m = (P[:, 0] >= lo) & (P[:, 0] < hi)
    print(f'{lo:5d}~{hi:4d} ms n={m.sum():3d}  ' + '  '.join(f'L{L}: {np.mean(P[m, 1] >= L) * 100:3.0f}%' for L in (10, 15, 20, 25, 30)))
tc = np.array(trig['c'])
for t in (120, 140, 160, 180, 200):
    print(f'c 전환이 +{t} ms 이후인 비율 {np.mean(tc > t) * 100:.0f}% (n={len(tc)})')
