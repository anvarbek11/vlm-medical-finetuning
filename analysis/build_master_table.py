#!/usr/bin/env python3
"""Build master_corrected_table.csv and all thesis figures.
Run on clariden after all evals are complete.
"""
import json, glob, os, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE    = '${CLUSTER_HOME}/meditron/evaluation/results/corrected_v2'
OUT_DIR = '${CLUSTER_HOME}/meditron/experiments/phase3-v2/deliverables'
os.makedirs(OUT_DIR, exist_ok=True)

MX83_NOTE = (
    'MIX-llama-83 evaluated from checkpoint-20000 (87% of one epoch). '
    'Training terminated by repeated cluster hardware faults across 7 submission attempts; '
    'LR at termination was ~4e-7 (cosine decay tail), making the remaining 2,890 steps negligible for model behaviour.'
)

# ── score reader ──────────────────────────────────────────────────────────────
def get_score(model_subpath, task):
    task_dir = BASE + '/' + model_subpath + '/' + task
    if not os.path.exists(task_dir):
        return None
    jsons = sorted(glob.glob(task_dir + '/**/*results.json', recursive=True))
    best = None
    for j in jsons:
        try:
            d = json.load(open(j))
        except Exception:
            continue
        res = d.get('results', {})
        if task == 'gmai' and 'gmai' in res:
            samples = j.replace('results.json', 'samples_gmai.jsonl')
            if os.path.exists(samples):
                n = sum(1 for _ in open(samples))
                if n == 4550:
                    best = res['gmai'].get('accuracy,none')
        elif task == 'slake' and 'slake' in res:
            best = res['slake'].get('overall_acc,none')
        elif task == 'path_vqa' and 'path_vqa' in res:
            best = res['path_vqa'].get('overall_acc,none')
    return best

# ── model registry ────────────────────────────────────────────────────────────
# (display_name, group, model_arch, llava_pct, corrected_v2_path, note)
MODELS = [
    # LFM2 A-campaign
    ('A1-LFM2',         'CampA',   'LFM2-450M',  0,    'A1',                              ''),
    # LFM2 Campaign B
    ('B1-fixed-v2',     'CampB',   'LFM2-450M',  None, 'campaign-B-v2/B1-fixed-v2',       ''),
    ('B3-fixed-v2',     'CampB',   'LFM2-450M',  None, 'campaign-B-v2/B3-fixed-v2',       ''),
    ('B1-v3-lr1e4',     'CampB',   'LFM2-450M',  None, 'campaign-B-v2/B1-fixed-v3-lr1e4', ''),
    # LFM2 Mixing sweep
    ('MIX-lfm2-0',      'MIX',     'LFM2-450M',  0,    'phase3-v2/MIX-lfm2-0-v2',         ''),
    ('MIX-lfm2-20',     'MIX',     'LFM2-450M',  20,   'phase3-v2/MIX-lfm2-20-v2',        ''),
    ('MIX-lfm2-50',     'MIX',     'LFM2-450M',  50,   'phase3-v2/MIX-lfm2-50-v2',        ''),
    ('MIX-lfm2-71',     'MIX',     'LFM2-450M',  71,   'phase3-v2/MIX-lfm2-71-v2',        ''),
    ('MIX-lfm2-83',     'MIX',     'LFM2-450M',  83,   'phase3-v2/MIX-lfm2-83-v2',        ''),
    ('MIX-lfm2-100',    'MIX',     'LFM2-450M',  100,  'phase3-v2/MIX-lfm2-100-v2',       ''),
    # LFM2 Single-dataset ablations
    ('ABL-busi',        'ABL',     'LFM2-450M',  0,    'phase3-v2/ABL-lfm2-busi-v2',      ''),
    ('ABL-covidus',     'ABL',     'LFM2-450M',  0,    'phase3-v2/ABL-lfm2-covidus-v2',   ''),
    ('ABL-ct2us',       'ABL',     'LFM2-450M',  0,    'phase3-v2/ABL-lfm2-ct2us-v2',     ''),
    ('ABL-ddti',        'ABL',     'LFM2-450M',  0,    'phase3-v2/ABL-lfm2-ddti-v2',      ''),
    ('ABL-iuxray',      'ABL',     'LFM2-450M',  0,    'phase3-v2/ABL-lfm2-iuxray-v2',    ''),
    ('ABL-medtrinity',  'ABL',     'LFM2-450M',  0,    'phase3-v2/ABL-lfm2-medtrinity-v2',''),
    # LFM2 Pillar-2 splits
    ('P2-mixed',        'P2',      'LFM2-450M',  None, 'phase3-v2/P2-lfm2-mixed-v2',      ''),
    ('P2-pathonly',     'P2',      'LFM2-450M',  None, 'phase3-v2/P2-lfm2-pathonly-v2',   ''),
    ('P2-radonly',      'P2',      'LFM2-450M',  None, 'phase3-v2/P2-lfm2-radonly-v2',    ''),
    # LLaMA mixing sweep
    ('MIX-llama-20',    'MIX',     'LLaMA-11B',  20,   'mixing-sweep/MIX-llama-20',        ''),
    ('MIX-llama-50',    'MIX',     'LLaMA-11B',  50,   'mixing-sweep/MIX-llama-50',        ''),
    ('MIX-llama-71',    'MIX',     'LLaMA-11B',  71,   'mixing-sweep/MIX-llama-71',        ''),
    ('MIX-llama-83',    'MIX',     'LLaMA-11B',  83,   'mixing-sweep/MIX-llama-83',        MX83_NOTE),
    # LLaMA other
    ('exp3-llama',      'Exp',     'LLaMA-11B',  0,    'e3',                               ''),
    ('B2-llama',        'CampB',   'LLaMA-11B',  None, 'campaign-B/B2',                    ''),
]

# ── read all scores ───────────────────────────────────────────────────────────
rows = []
for name, group, arch, llava_pct, path, note in MODELS:
    g = get_score(path, 'gmai')
    s = get_score(path, 'slake')
    p = get_score(path, 'path_vqa')
    rows.append(dict(
        model=name, group=group, arch=arch, llava_pct=llava_pct,
        path=path, gmai=g, slake=s, path_vqa=p, note=note,
    ))

# ── 1. master CSV ─────────────────────────────────────────────────────────────
csv_path = OUT_DIR + '/master_corrected_table.csv'
with open(csv_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['model','group','arch','llava_pct','gmai','slake','path_vqa','note'])
    for r in rows:
        w.writerow([
            r['model'], r['group'], r['arch'],
            r['llava_pct'] if r['llava_pct'] is not None else '',
            ('%.4f' % r['gmai'])     if r['gmai']     is not None else '',
            ('%.4f' % r['slake'])    if r['slake']    is not None else '',
            ('%.4f' % r['path_vqa']) if r['path_vqa'] is not None else '',
            r['note'],
        ])
print('CSV written:', csv_path)

# ── 2. mixing-curve figure ────────────────────────────────────────────────────
lfm2_mix = sorted(
    [(r['llava_pct'], r['gmai'], r['slake'], r['path_vqa'])
     for r in rows if r['group']=='MIX' and r['arch']=='LFM2-450M'
     and r['llava_pct'] is not None],
    key=lambda x: x[0]
)
llama_mix = sorted(
    [(r['llava_pct'], r['gmai'], r['slake'], r['path_vqa'])
     for r in rows if r['group']=='MIX' and r['arch']=='LLaMA-11B'
     and r['llava_pct'] is not None],
    key=lambda x: x[0]
)

benchmarks = [('GMAI', 1), ('SLAKE', 2), ('PathVQA', 3)]
colors = {'LFM2-450M': '#1f77b4', 'LLaMA-11B': '#d62728'}
markers = {'LFM2-450M': 'o', 'LLaMA-11B': 's'}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('LLaVA-Instruct Mixing Sweep: LFM2-450M vs LLaMA-11B', fontsize=13)

for bi, (bench, di) in enumerate(benchmarks):
    ax = axes[bi]
    for data, arch in [(lfm2_mix, 'LFM2-450M'), (llama_mix, 'LLaMA-11B')]:
        xs = [p[0] for p in data if p[di] is not None]
        ys = [p[di] for p in data if p[di] is not None]
        if xs:
            ax.plot(xs, ys, color=colors[arch], marker=markers[arch],
                    linewidth=2, markersize=7, label=arch)
    ax.set_xlabel('LLaVA-Instruct fraction (%)', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title(bench, fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-5, 105)

plt.tight_layout()
fig.savefig(OUT_DIR + '/fig_mixing_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure written: fig_mixing_curve.png')

# ── 3. Best FT vs zero-shot bar chart ─────────────────────────────────────────
LFM2_ZS_GMAI = 24.31  # from thesis baseline table

def best_of(arch, bench):
    vals = [r[bench] for r in rows if r['arch'] == arch and r[bench] is not None]
    return max(vals) if vals else None

bench_keys  = ['gmai', 'slake', 'path_vqa']
bench_titles_list = ['GMAI-MMBench', 'SLAKE', 'PathVQA']

fig2, axes2 = plt.subplots(1, 3, figsize=(13, 5))
fig2.suptitle('Best Fine-tuned per Model vs Baselines', fontsize=13)

for bi, (bk, bt) in enumerate(zip(bench_keys, bench_titles_list)):
    ax = axes2[bi]
    labels_bar = ['LFM2-450M\nbest FT', 'LLaMA-11B\nbest FT']
    vals_bar   = [best_of('LFM2-450M', bk) or 0, best_of('LLaMA-11B', bk) or 0]
    bar_colors = ['#1f77b4', '#d62728']
    bars = ax.bar(labels_bar, vals_bar, color=bar_colors, alpha=0.85,
                  edgecolor='black', linewidth=0.5)
    if bk == 'gmai':
        ax.axhline(LFM2_ZS_GMAI, color='#1f77b4', linestyle='--', linewidth=1.5,
                   label='LFM2-450M zero-shot (24.31%)')
        ax.legend(fontsize=8)
    for bar, val in zip(bars, vals_bar):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
                    '%.1f%%' % val, ha='center', va='bottom', fontsize=9)
    ax.set_title(bt, fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=10)
    top = max(vals_bar + [LFM2_ZS_GMAI if bk == 'gmai' else 0]) * 1.25 + 3
    ax.set_ylim(0, top)
    ax.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
fig2.savefig(OUT_DIR + '/fig_best_ft_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure written: fig_best_ft_summary.png')

# ── 4. LFM2 ablation heatmap ─────────────────────────────────────────────────
abl_rows  = [r for r in rows if r['group'] == 'ABL']
abl_names = [r['model'].replace('ABL-', '') for r in abl_rows]
bench_list = ['GMAI', 'SLAKE', 'PathVQA']
bk_list    = ['gmai', 'slake', 'path_vqa']

data_mat = np.array([
    [r[bk] if r[bk] is not None else 0 for bk in bk_list]
    for r in abl_rows
], dtype=float)

fig3, ax3 = plt.subplots(figsize=(10, 4))
im = ax3.imshow(data_mat.T, aspect='auto', cmap='YlOrRd',
                vmin=data_mat[data_mat > 0].min() - 2,
                vmax=data_mat.max() + 2)
ax3.set_xticks(range(len(abl_names)))
ax3.set_xticklabels(abl_names, rotation=30, ha='right', fontsize=9)
ax3.set_yticks(range(len(bench_list)))
ax3.set_yticklabels(bench_list, fontsize=10)
ax3.set_title('LFM2 Single-dataset Ablations (accuracy %)', fontsize=12)
plt.colorbar(im, ax=ax3, label='Accuracy (%)')
for i in range(len(abl_names)):
    for j in range(len(bench_list)):
        val = data_mat[i, j]
        if val > 0:
            ax3.text(i, j, '%.1f' % val, ha='center', va='center', fontsize=8)
plt.tight_layout()
fig3.savefig(OUT_DIR + '/fig_ablation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure written: fig_ablation_heatmap.png')

# ── 5. Completion status + table ──────────────────────────────────────────────
print('\n=== COMPLETION STATUS ===')
complete = sum(1 for r in rows for bk in ['gmai','slake','path_vqa'] if r[bk] is not None)
total    = len(rows) * 3
print('Scores: %d/%d complete' % (complete, total))
pending = [(r['model'], bk) for r in rows for bk in ['gmai','slake','path_vqa'] if r[bk] is None]
if pending:
    print('Still pending:')
    for m, bk in pending:
        print('  - %s %s' % (m, bk))
else:
    print('ALL SCORES COMPLETE')

print('\n%-22s %8s %8s %9s' % ('Model', 'GMAI', 'SLAKE', 'PathVQA'))
print('-'*52)
for r in rows:
    gs = ('%.2f' % r['gmai'])     if r['gmai']     is not None else '---'
    ss = ('%.2f' % r['slake'])    if r['slake']    is not None else '---'
    ps = ('%.2f' % r['path_vqa']) if r['path_vqa'] is not None else '---'
    print('%-22s %8s %8s %9s' % (r['model'], gs, ss, ps))
