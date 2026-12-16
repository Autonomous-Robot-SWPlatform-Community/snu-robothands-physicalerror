#!/usr/bin/env python3
"""[SwitchGate] 세트 설명은 --sets <sets/*.yaml> 에서 읽음 (폴더별 사본 3벌을 하나로)
[SwitchGate] 결과 폴더는 --out 으로 받음 (d2ws.py 가 넘김)
[worksets30 12/08] SETS_DESC 만 S12~S41 로 바꿈
[worksets_fig_12072045] 캔은 기록 여부만 표시 (판단 안 함). worksets 결과 모으기 (2026-12-07): runs.csv 의 유효 run 만 → SUMMARY.md
- 세트 × case 표, case 별 전체 합계 ("여러 경쟁 작업 환경 합친 통계")
- 이탈 = SC 시작 때 오른팔 min V > 1 / 미션 성공 = 왼손이 옮긴 캔(시작→오른팔 출발 직전 가장 많이 움직인 캔)이 출발 직전·run 끝 모두 서 있음
    python3 collect.py --out <결과 폴더> --sets <sets/*.yaml>   (d2ws.py 가 끝날 때 자동 실행)
"""
import argparse
import csv
import os
from collections import defaultdict

import sets as setfile   # runner/sets.py

O = None   # 결과 폴더 (--out)
SETS_DESC = {}   # --sets 파일에서 (main)
CASES = {'a': '정적·보류 off', 'b': '동적·보류 off', 'c': '동적·보류 on'}


def cell(xs):
    n = len(xs)
    return '-' if n == 0 else f'{sum(xs)}/{n} ({100 * sum(xs) / n:.0f}%)'


def main():
    global O
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='d2ws.py 결과 폴더 (runs.csv 가 있는 곳)')
    ap.add_argument('--sets', required=True, help='세트 파일 (sets/*.yaml)')
    A = ap.parse_args()
    O = os.path.abspath(A.out)
    SETS_DESC.update(setfile.desc(A.sets))
    p = os.path.join(O, 'runs.csv')
    rows = [r for r in csv.DictReader(open(p))] if os.path.exists(p) else []
    val = [r for r in rows if r['valid'] == '1']
    inv = [r for r in rows if r['valid'] != '1']
    sets = sorted({r['phase'] for r in val})
    by = defaultdict(lambda: {'esc': [], 'snap': []})
    for r in val:
        for k in (r['phase'], 'ALL'):
            by[(k, r['case'])]['esc'].append(int(r['result'] == '실패'))
            by[(k, r['case'])]['snap'].append(int(all(r.get(x) == '1' for x in ('snap_start', 'snap_pre', 'snap_end'))))
    L = ['# 작업 세트 실험 합계', '',
         '이탈 = SC 시작 때 오른팔 min V > 1.',
         '캔: 판단하지 않고 기록만 (run 폴더 snap_start / snap_pre / snap_end 에 사진·cans.json). 표에는 세 기록이 다 남은 run 수만.',
         '유효 run 만 셈 (오류 전 오검출 등 무효는 뺌). 세트 정의:', '']
    L += [f'- {s}: {SETS_DESC.get(s, "?")}' for s in sets] + ['']
    L += ['| 세트 | case | 유효 run | 이탈 | 캔 기록 완전 |', '|---|---|---|---|---|']
    for s in sets + ['ALL']:
        for c in CASES:
            b = by.get((s, c))
            if not b or not b['esc']:
                continue
            L.append(f'| {"전체 합계" if s == "ALL" else s} | {c} ({CASES[c]}) | {len(b["esc"])} | {cell(b["esc"])} | {cell(b["snap"])} |')
    L += ['', f'무효 run {len(inv)}개:']
    L += [f'- {r["phase"]} {r["case"]} {r["dir"]}: {r["note"]}' for r in inv]
    L += ['', '## run 별', '', '| 세트 | case | 폴더 | SC 때 V | 결과 | 캔 기록 시작/직전/끝 |', '|---|---|---|---|---|---|']
    for r in val:
        L.append(f'| {r["phase"]} | {r["case"]} | {r["dir"]} | {r["vmin_sc"]} | {"이탈" if r["result"] == "실패" else "안전"} '
                 f'| {r.get("snap_start", "")}/{r.get("snap_pre", "")}/{r.get("snap_end", "")} |')
    open(os.path.join(O, 'SUMMARY.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L[:len(L)]))


if __name__ == '__main__':
    main()
