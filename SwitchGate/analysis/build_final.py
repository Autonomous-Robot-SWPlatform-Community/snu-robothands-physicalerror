#!/usr/bin/env python3
"""최종 그림용 15세트 모으기 (2026-12-08 2차, 사용자 지정; 20sets 폴더 build.py 복사본). 원본은 읽기·복사만.
[SwitchGate] 고른 세트는 sets/final_15.yaml, 세트 정의는 sets/*.yaml 에서 읽음. 경로는 config/paths.yaml (results_dir)
    python3 build_final.py [--select final_15.yaml] [--out <폴더>] [--no-copy]
- b 가 이탈 안 한 세트 전부: S1 (r1, 3회 모두 b 안전 → 1회분), S3, S4, S8, S9, T1
- b 가 이탈한 세트는 c 허용 많은 순으로 채워 15개: T7~T12 (허용 2) + T2, T4, T6 (허용 1)
- 뺀 것: S2 S5 S6 S7 S10 S11 (c 허용 0), T5 (job 2 판정 안 함), T3 (사용자 선택), T13 (a 만)
출력: runs/<세트>/<case>/ (run 폴더 복사), runs.csv, events.csv, decisions.csv, RESULT.md
"""
import argparse, csv, os, shutil, collections, sys
import yaml
SG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SG, 'common')); sys.path.insert(0, os.path.join(SG, 'runner'))
from paths import get as sg_path   # noqa: E402
import sets as setfile          # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('--select', default='final_15.yaml', help='고른 세트 파일 (sets/)')
ap.add_argument('--out', help='출력 폴더 (기본 <results_dir>/final_15sets)')
ap.add_argument('--no-copy', action='store_true', help='run 폴더 복사(runs/) 안 함')
A = ap.parse_args()
E = sg_path('results_dir')
O = os.path.abspath(A.out or os.path.join(E, 'final_15sets')); os.makedirs(O, exist_ok=True)
SEL = yaml.safe_load(open(setfile.resolve(A.select), encoding='utf-8'))
SRC = [(x['folder'], x['sets'], str(x['rep'])) for x in SEL['sources']]
KIND = SEL['kind']
SETFILE = {x['folder']: x['sets_file'] for x in SEL['sources']}
def setdef(top, s):
    return setfile.jobs(SETFILE[top])[s]
rows, ev_out, dec_out = [], [], []
for top, sets, rep in SRC:
    R = [r for r in csv.DictReader(open(f'{E}/{top}/runs.csv')) if r['valid'] == '1']
    for s in sets:
        evs = list(csv.DictReader(open(f'{E}/{top}/{s}/events.csv')))
        for c in 'abc':
            m = [r for r in R if r['phase'] == s and r['case'] == c and r['rep'] == rep]
            assert len(m) == 1, (s, c, m)
            r = m[0]; src = f'{E}/{top}/{r["dir"]}'; dst = f'{O}/runs/{s}/{c}'
            if not A.no_copy and not os.path.exists(dst):
                shutil.copytree(src, dst)
            sel = os.path.join(src, 'noise', 'n001.csv')
            my = [e for e in evs if e['se_log'] == sel]
            fo = next(float(e['t_run']) for e in my if e['event'] == 'fault_on')
            def t(ev):
                x = next((e for e in my if e['event'] == ev), None)
                return '' if x is None else f'{(float(x["t_run"]) - fo) * 1000:+.0f}'
            ds = [e for e in my if e['event'] == 'candidate']
            for i, e in enumerate(ds, 1):
                n = e['note']
                dec_out.append(dict(set=s, case=c, job=i, decision=e['decision'], margin_ms=e['margin_right'],
                                    need_ms=n.split('need=')[1].split()[0] if 'need=' in n else '',
                                    t_ms=f'{(float(e["t_run"]) - fo) * 1000:+.0f}'))
            for e in my:
                ev_out.append(dict(set=s, case=c, **e))
            rows.append(dict(set=s, kind=KIND[s], jobs=setdef(top, s), case=c, src=f'{top}/{r["dir"]}',
                             vmin_sc=r['vmin_sc'], result='이탈' if r['result'] == '실패' else '안전',
                             trigger_ms=t('trigger'), sc_ms=t('sc_start'),
                             decisions=' / '.join(e['decision'] for e in ds)))
def w(name, L):
    with open(f'{O}/{name}', 'w', newline='') as f:
        x = csv.DictWriter(f, fieldnames=list(L[0])); x.writeheader(); x.writerows(L)
w('runs.csv', rows); w('events.csv', ev_out); w('decisions.csv', dec_out)
# RESULT.md
by = collections.defaultdict(list)
for r in rows: by[r['case']].append(r['result'] == '이탈')
cd = collections.Counter(d['decision'] for d in dec_out if d['case'] == 'c')
sets = list(dict.fromkeys(r['set'] for r in rows))
L = ['# 최종 그림용 15세트 결과', '',
     '만든 날: 2026-12-08. build.py 로 원본 3개 폴더에서 복사 (원본 수정 없음). 시각은 오류(fault_on) 기준 ms.',
     'case: a 정적·보류 off / b 동적·보류 off / c 동적+보류. 이탈 = SC 시작 때 오른팔 min V > 1.', '',
     '## 고른 기준 (사용자 결정)',
     '- b 가 이탈 안 한 세트는 모두: S1 (r1 1회분, 3회 모두 b 안전), S3, S4, S8, S9, T1',
     '- b 가 이탈한 세트는 c 허용이 많은 것부터 채워 15개: T7~T12 (허용 2번), T2, T4, T6 (허용 1번)',
     '- 뺀 것: S2·S5·S6·S7·S10·S11 (c 허용 0), T5 (job 2 판정 안 함), T3 (허용 1번 중 사용자 선택), T13 (a 만 끝남)', '',
     '## 합계 (15세트 × a·b·c = 45 run)', '', '| case | 이탈 |', '|---|---|']
for c in 'abc':
    L.append(f'| {c} | {sum(by[c])}/{len(by[c])} ({100 * sum(by[c]) / len(by[c]):.0f}%) |')
nd = cd['allow'] + cd['hold']
L += ['', f'c 의 job 판정: 허용 {cd["allow"]} / 보류 {cd["hold"]} (허용률 {100 * cd["allow"] / nd:.0f}%, 판정 {nd}번)'
      + (f', 판정 안 함(after_trigger) {cd["after_trigger"]}' if cd['after_trigger'] else ''), '',
      '## 세트별', '', '| 세트 | 종류 | job (제출 s : 길이 ms) | a | b | c | c 판정 |', '|---|---|---|---|---|---|---|']
for s in sets:
    rr = {r['case']: r for r in rows if r['set'] == s}
    f = lambda c: f'{rr[c]["result"]} {float(rr[c]["vmin_sc"]):.2f}'
    L.append(f'| {s} | {rr["a"]["kind"]} | {rr["a"]["jobs"]} | {f("a")} | {f("b")} | {f("c")} | {rr["c"]["decisions"]} |')
open(f'{O}/RESULT.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
