#!/usr/bin/env python3
"""그림용 데이터 추출 (2026-12-07). 대상: 유효 run 전부 (fig_12072045 S1·S2 + worksets_div S3~S11)
B 표 (run 별): 세트, job1 길이(지연), case, 오류 기준 전환 요청·SC 시각, 그때 V, 이탈 여부
C 표 (job 판정 별): 판정 순간 V, 허용 여유(margin, 로그값), 허용 job 길이 = margin − TD 16.7, 요청 길이, 판정
V 는 판정 직전 프레임 q, q̇ 로 se_rres 다시 계산 (job2_score_decision.py 와 같은 방법)"""
import csv, os, sys
import numpy as np
SG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SG, 'relay', 'se_final')); sys.path.insert(0, os.path.join(SG, 'common'))
from paths import get as sg_path   # noqa: E402
from se_rres import RResBudget
rb = RResBudget('right', R_hat=33.0)
E = sg_path('results_dir')
DIRS = [os.path.join(E, '20261207_worksets_fig_12072045'), os.path.join(E, '20261207_worksets_div')]
O = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()   # 출력 폴더 (기본: 지금 폴더)
os.makedirs(O, exist_ok=True)
TD = 16.7

def frame(se, st):
    F = [f for f in csv.DictReader(open(se)) if f['stamp'] and float(f['stamp']) <= st]
    f = F[-1]
    q = [float(f[f'q_right_{j}']) for j in range(3, 8)]; qd = [float(f[f'qd_right_{j}']) for j in range(3, 8)]
    x = rb._x(q, qd)
    return float(rb._V(x[None])[0].min()), float(rb.allow(q, qd)), float(f['score_right'])

B, C = [], []
for D in DIRS:
    cache = {}
    for r in csv.DictReader(open(os.path.join(D, 'runs.csv'))):
        if r['valid'] != '1':
            continue
        ph = r['phase']
        if ph not in cache:
            cache[ph] = list(csv.DictReader(open(os.path.join(D, ph, 'events.csv'))))
        se = os.path.join(D, r['dir'], 'noise', 'n001.csv')
        ev = [e for e in cache[ph] if e['se_log'] == se]
        g = lambda k: next((e for e in ev if e['event'] == k), None)
        fo = float(g('fault_on')['t_ref'])
        cfg = g('config')['note']
        jobs = cfg.split('cand_fault=')[1].split(' matrix')[0]
        trg, sc = g('trigger'), g('sc_start')
        L1 = float(next(e for e in ev if e['event'] == 'candidate_sent')['b_now'] and 0 or next(e for e in ev if e['event'] == 'candidate_sent')['b_job'])
        B.append(dict(set=ph, jobs=jobs, L1_ms=L1, case=r['case'], run=r['dir'],
                      t_trigger_ms=round((float(trg['t_ref']) - fo) * 1e3), V_trigger=trg['vmin_right'],
                      t_sc_ms=round((float(sc['t_ref']) - fo) * 1e3), V_sc=sc['vmin_right'],
                      escape=int(float(sc['vmin_right']) > 1)))
        for e in ev:
            if e['event'] != 'candidate' or e['decision'] == 'after_trigger':
                continue
            V, Ra, s = frame(se, float(e['stamp']))
            m = float(e['margin_right'])
            C.append(dict(set=ph, case=r['case'], run=r['dir'], job=e['note'].split()[0].split('-')[-1],
                          t_req_ms=round((float(e['t_ref']) - fo) * 1e3), V_now=round(V, 3), margin_ms=m,
                          allow_job_ms=round(m - TD, 1), R_allow_recalc_ms=round(Ra, 1), req_job_ms=float(e['b_job']),
                          decision=e['decision'], run_escape=B[-1]['escape']))
for name, rows in (('figB_runs.csv', B), ('figC_decisions.csv', C)):
    w = csv.DictWriter(open(os.path.join(O, name), 'w', newline=''), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(name, len(rows))
