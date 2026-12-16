"""허용 세트 생성기 (allowjob1 의 gen.py = v1, gen2.py = v2 를 하나로). 시드·난수 호출 순서는 원본과 같아 같은 세트가 나옴.
    python3 gen_sets.py v1|v2 [--tsv]   기본 출력은 sets/*.yaml 의 sets: 항목 형식
- v1 (시드 20261208): T2~T31, job 2개 (job 1 = c 허용용 짧은 job, job 2 = c 보류용 긴 job), b 이탈형/안전형 번갈아
- v2 (시드 202612082): T7~T31, job 3개 (짧은 job 2개 + 긴 job 1개), 허용률 높이기
- sets/T1_T31.yaml = T1 (손으로 정함) + v1 의 T2~T6 + v2 의 T7~T31
허용 길이 p5 (오류 기준 ms → 허용 길이 ms): -800 33, -600 26, -500 21, -400 15, -300 12 (analysis/allow_timeline.py)"""
import random, sys
import yaml

def v1():
    R = random.Random(20261208); out = []; seen = {'-0.60:20,0.00:1200'}
    while len(out) < 30:
        esc = len(out) % 2 == 0
        s1 = R.choice([x / 100 for x in range(-80, -49, 5)])
        L1 = R.choice([10, 15] + ([20] if s1 <= -0.55 else []) + ([25] if s1 <= -0.60 else []))
        s2 = R.choice([-0.05, -0.04, -0.03, -0.02, -0.01] if esc else [0.05, 0.06, 0.07, 0.08])
        L2 = R.choice(range(1000, 1700, 100))
        k = f'{s1:.2f}:{L1},{s2:.2f}:{L2}'
        if k in seen: continue
        seen.add(k); out.append((f'T{2 + len(out)}', k, 'b 이탈형' if esc else 'b 안전형'))
    return out

def v2():
    R = random.Random(202612082); out = []; seen = set()
    while len(out) < 25:
        esc = len(out) % 2 == 1
        s1 = R.choice([x / 100 for x in range(-80, -49, 5)])
        L1 = R.choice([10, 15] + ([20] if s1 <= -0.55 else []) + ([25] if s1 <= -0.60 else []))
        s2 = R.choice([-0.45, -0.40, -0.35, -0.30])
        L2 = R.choice([10, 15] if s2 <= -0.40 else [10])
        s3 = R.choice([-0.05, -0.04, -0.03, -0.02, -0.01] if esc else [0.05, 0.06, 0.07, 0.08])
        L3 = R.choice(range(1000, 1700, 100))
        k = f'{s1:.2f}:{L1},{s2:.2f}:{L2},{s3:.2f}:{L3}'
        if k in seen: continue
        seen.add(k); out.append((f'T{7 + len(out)}', k, ('job3 오류 전' if esc else 'job3 오류 뒤') + ' (3 job)'))
    return out

if __name__ == '__main__':
    out = {'v1': v1, 'v2': v2}[sys.argv[1]]()
    if '--tsv' in sys.argv:
        for o in out: print(*o, sep='\t')
    else:
        yaml.safe_dump({'sets': {n: {'jobs': j, 'note': d} for n, j, d in out}}, sys.stdout, allow_unicode=True, sort_keys=False)
