#!/usr/bin/env python3
"""그림 B (a vs b), 그림 C (b vs c) — figB_runs.csv, figC_decisions.csv 로 그림 (2026-12-07)"""
import csv, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.8})
CA, CB, CC = '#8a8f98', '#2a6fdb', '#e8710a'   # a 회색, b 파랑, c 주황
B = list(csv.DictReader(open('figB_runs.csv')))
C = list(csv.DictReader(open('figC_decisions.csv')))

# ---------- 그림 B
Ls = sorted({float(r['L1_ms']) for r in B})
pos = {L: i for i, L in enumerate(Ls)}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for case, col, dx, lab in (('a', CA, -0.15, 'a: 정적 SE'), ('b', CB, 0.15, 'b: 동적 SE')):
    R = [r for r in B if r['case'] == case]
    x = np.array([pos[float(r['L1_ms'])] + dx for r in R])
    t = np.array([float(r['t_trigger_ms']) for r in R]); v = np.array([float(r['V_sc']) for r in R])
    ax[0].scatter(x, t, s=46, color=col, edgecolor='white', linewidth=1.2, label=lab, zorder=3)
    ax[1].scatter(x, v, s=46, color=col, edgecolor='white', linewidth=1.2, label=lab, zorder=3)
s9 = next(r for r in B if r['run'] == 'S9/a/r1')
ax[0].annotate('S9 a: 요청 +76 ms\n(점수가 빨리 오른 run)', (pos[80.0] - 0.15, 76), (0.6, 20), fontsize=8,
               arrowprops=dict(arrowstyle='-', color='#999'))
ax[1].axhline(1, color='#c0392b', lw=1.2, ls='--'); ax[1].text(len(Ls) - 0.5, 1.12, 'V = 1 (이탈 기준)', ha='right', fontsize=8, color='#c0392b')
ax[1].axvspan(4.5, len(Ls) - 0.5, color='#f4f4f4', zorder=0)
ax[1].text(7.5, 7.6, '긴 job: b 도 job 끝까지 대기 → 보류(c) 필요', ha='center', fontsize=8, color='#555')
for a_ in ax:
    a_.set_xticks(range(len(Ls))); a_.set_xticklabels([f'{L:g}' for L in Ls])
    a_.set_xlabel('job 1 길이 L [ms] (오류 직후 들어온 블로킹 지연)')
    a_.legend(frameon=False, loc='upper left')
ax[0].set_ylabel('오류 → 전환 요청 [ms]'); ax[0].set_title('전환 요청 시점')
ax[1].set_ylabel('SC 시작 때 V'); ax[1].set_title('SC 시작 때 안전 상태'); ax[1].set_ylim(0, 8)
ax[1].legend(frameon=False, loc='upper left', bbox_to_anchor=(0, 0.93))
fig.suptitle('같은 지연에서 정적(a) vs 동적(b) SE  — a·b 각 15 run', fontsize=12)
fig.tight_layout(); fig.savefig('figB.png', dpi=200); fig.savefig('figB.pdf')

# ---------- 그림 C
fig, ax = plt.subplots(figsize=(7.5, 6))
V = np.array([float(r['V_now']) for r in C]); A = np.array([float(r['allow_job_ms']) for r in C])
ax.scatter(V, A, s=22, color='#333', alpha=0.55, label='허용 가능한 job 길이 (판정 74회)', zorder=3)
k = (0, 0)
for case, col, lab in (('b', CB, 'b 요청 job (보류 없음 → 허용)'), ('c', CC, 'c 요청 job (보류)')):
    R = [r for r in C if r['case'] == case]
    for esc in (1, 0):
        S = [r for r in R if int(r['run_escape']) == esc]
        if not S: continue
        ax.scatter([float(r['V_now']) for r in S], [float(r['req_job_ms']) for r in S], s=54, marker='o' if case == 'b' else 'X',
                   facecolor=col if (case == 'c' or esc) else 'white', edgecolor=col, linewidth=1.4, zorder=4,
                   label=f'{lab}, run {"이탈" if esc else "안전"} ({len(S)})')
ax.set_yscale('symlog', linthresh=100, linscale=1.2)
ax.set_yticks([-20, 0, 20, 40, 60, 80, 100, 300, 1000, 2000]); ax.set_yticklabels(['-20', '0', '20', '40', '60', '80', '100', '300', '1000', '2000'])
ax.axhline(0, color='#999', lw=0.8)
ax.set_xlabel('판정 순간 로봇 안전 상태 V'); ax.set_ylabel('job 길이 [ms]')
ax.set_title('안전 상태에 따른 허용 job 길이와 실제 요청 (b vs c)')
ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2)
fig.tight_layout(); fig.savefig('figC.png', dpi=200); fig.savefig('figC.pdf')
print('ok', k)
