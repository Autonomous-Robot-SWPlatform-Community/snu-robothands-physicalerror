#!/usr/bin/env python3
"""후보 A 그림 (2026-12-08): 같은 20 ms job, 오류 전 허용 / 오류 뒤 보류 (case c)
왼쪽: x = 판정 순간 V, y = 허용 가능한 job 길이 (그림 C 와 같은 축). 회색 = 기존 판정 74회
오른쪽: 두 run 의 시간에 따른 허용 길이 (SE 로그 프레임 재계산), 판정·전환 시각 표시"""
import csv, os, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SG, 'relay', 'se_final')); sys.path.insert(0, os.path.join(SG, 'common'))
from paths import get as sg_path   # noqa: E402
from se_rres import RResBudget
rb = RResBudget('right', R_hat=33.0)
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.8})
O = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(sg_path('results_dir'), '20261208_holdA')   # holdA 실험 폴더 (그림도 여기에)
TD = 16.7; JOB = 20
CAL, CHD = '#2a6fdb', '#e8710a'   # 허용 파랑, 보류 주황
def Vx(f):
    q = [float(f[f'q_right_{j}']) for j in range(3, 8)]; qd = [float(f[f'qd_right_{j}']) for j in range(3, 8)]
    return float(rb._V(rb._x(q, qd)[None])[0].min()), rb.allow(q, qd) - 33 - TD
runs = []
for S, col, lab in (('Aallow', CAL, '오류 전 발행 (−0.60 s)'), ('Ahold', CHD, '오류 뒤 발행 (+0.10 s)')):
    se = os.path.join(O, S, 'c', 'r1', 'noise', 'n001.csv')
    ev = [e for e in csv.DictReader(open(os.path.join(O, S, 'events.csv'))) if e['se_log'] == se]
    g = lambda k: next(e for e in ev if e['event'] == k)
    fo, cand, trg, sc = g('fault_on'), g('candidate'), g('trigger'), g('sc_start')
    F = list(csv.DictReader(open(se)))
    fr = [f for f in F if f['stamp'] and float(f['stamp']) <= float(cand['stamp'])][-1]
    Vd, _ = Vx(fr)
    i0 = next(i for i, f in enumerate(F) if f['fault'] == '1'); t0 = float(F[i0]['t'])
    T, A = [], []
    for f in F:
        t = (float(f['t']) - t0) * 1e3
        if -800 <= t <= 400 and f['mode'] == 'ai':
            T.append(t); A.append(Vx(f)[1])
    tf = float(fo['t_ref'])
    runs.append(dict(S=S, col=col, lab=lab, V=Vd, allow=float(cand['margin_right']) - TD, dec=cand['decision'],
                     t_dec=(float(cand['t_ref']) - tf) * 1e3, t_trg=(float(trg['t_ref']) - tf) * 1e3,
                     V_sc=float(sc['vmin_right']), T=np.array(T), A=np.array(A)))
    print(S, round(Vd, 3), runs[-1]['allow'], cand['decision'], round(runs[-1]['t_dec']), round(runs[-1]['t_trg']), sc['vmin_right'])

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[1, 1.15]))
# 왼쪽
C = list(csv.DictReader(open(os.path.join(sg_path('results_dir'), '20261207_fig_data', 'figC_decisions.csv'))))
ax[0].scatter([float(r['V_now']) for r in C], [float(r['allow_job_ms']) for r in C], s=18, color='#999', alpha=0.5,
              label='기존 판정 74회의 허용 가능 길이', zorder=2)
ax[0].axhline(JOB, color='#333', lw=1.4, ls='--'); ax[0].text(0.585, JOB + 2, '요청 job 20 ms', ha='right', fontsize=9)
for r in runs:
    ok = r['dec'] == 'allow'
    ax[0].scatter(r['V'], r['allow'], s=110, color=r['col'], edgecolor='white', linewidth=1.5, zorder=4,
                  label=f"{r['lab']}: V {r['V']:.2f} → {'허용' if ok else '보류'}, 이탈 없음 (SC 때 V {r['V_sc']:.2f})")
    ax[0].annotate('', (r['V'], JOB), (r['V'], r['allow']), arrowprops=dict(arrowstyle='-', color=r['col'], lw=1.2, ls=':'))
ax[0].axhspan(-40, JOB, color='#fdf0e6', zorder=0); ax[0].text(0.585, -33, '허용 길이 < 20 ms → 보류 영역', ha='right', fontsize=8.5, color=CHD)
ax[0].set_xlim(0, 0.6); ax[0].set_ylim(-40, 85)
ax[0].set_xlabel('판정 순간 로봇 안전 상태 V'); ax[0].set_ylabel('허용 가능한 job 길이 [ms]')
ax[0].set_title('안전 상태에 따른 판정 (같은 20 ms job)')
ax[0].legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.14))
# 오른쪽
for r in runs:
    ax[1].plot(r['T'], r['A'], color=r['col'], lw=1.6, label=r['lab'])
    ax[1].scatter(r['t_dec'], r['allow'], s=90, color=r['col'], edgecolor='white', linewidth=1.5, zorder=4)
    ax[1].annotate(f"판정: {'허용' if r['dec'] == 'allow' else '보류'}", (r['t_dec'], r['allow']),
                   (r['t_dec'] + (40 if r['dec'] == 'allow' else -230), r['allow'] + (12 if r['dec'] == 'allow' else -14)),
                   fontsize=9, color=r['col'], arrowprops=dict(arrowstyle='-', color=r['col']))
    ax[1].axvline(r['t_trg'], color=r['col'], lw=0.9, ls=':')
ax[1].axvspan(runs[0]['t_dec'] + 7, runs[0]['t_dec'] + 27, color=CAL, alpha=0.18, lw=0)
ax[1].text(runs[0]['t_dec'] + 30, -30, 'job 실행\n(20 ms)', fontsize=8, color=CAL)
ax[1].axhline(JOB, color='#333', lw=1.4, ls='--')
ax[1].axvline(0, color='#c0392b', lw=1.2); ax[1].text(5, 78, '오류 시작', color='#c0392b', fontsize=9)
ax[1].text(max(r['t_trg'] for r in runs) + 6, 62, '점선: 각 run 의\nSC 전환 요청', fontsize=8, color='#555')
ax[1].set_ylim(-40, 85); ax[1].set_xlim(-800, 400)
ax[1].set_xlabel('오류 기준 시각 [ms]'); ax[1].set_ylabel('허용 가능한 job 길이 [ms]')
ax[1].set_title('시간에 따른 허용 가능 길이 (두 run)')
ax[1].legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2)
fig.suptitle('보류(c): 같은 20 ms job — 안전할 때 허용, 위험할 때 보류 (둘 다 이탈 없음)', fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(O, 'figA.png'), dpi=200); fig.savefig(os.path.join(O, 'figA.pdf'))
