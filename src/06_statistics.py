"""Correlations, Wilcoxon tests with Holm adjustment, and the scatter figure."""
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

W = os.environ.get("OUT_DIR", "results") + "/"
FIG = Path(os.environ.get("FIG_DIR", "figures"))
FIG.mkdir(parents=True, exist_ok=True)
KEYS = ['model', 'source', 'target']
MODELS = ['ExtraTrees', 'LightGBM']
MEASURES = ['ks', 'js', 'wasserstein']

res = pd.read_csv(W + 'results.csv')
res['ba'] = (res.recall + 1 - res.fpr) / 2
mean = res.groupby(KEYS)[['f1', 'auc', 'fpr', 'recall', 'ba']].mean()
cross = mean[mean.index.get_level_values('source') != mean.index.get_level_values('target')].copy()
for col in ['f1', 'auc', 'ba']:
    own = {(m, s): mean.loc[(m, s, s), col] for m, s, _ in mean.index}
    cross['loss_' + col] = [own[(m, s)] - v for (m, s, _), v in cross[col].items()]

imp = pd.read_csv(W + 'importance.csv')
d = pd.read_csv(W + 'drift.csv').merge(imp, on=['seed', 'source', 'feature'])
d = d[d.source != d.target]
group = ['seed', 'model', 'view', 'source', 'target']
for m in MEASURES:
    d['weighted_' + m] = d[m] * d['importance']
    d['unweighted_' + m] = d[m] / d.groupby(group)[m].transform('size')
cols = [f'{w}_{m}' for w in ['weighted', 'unweighted'] for m in MEASURES]
scores = d.groupby(group)[cols].sum().groupby(['model', 'view', 'source', 'target']).mean()

rows = []
for model in MODELS:
    for view in ['natural', 'balanced']:
        s = scores.loc[(model, view)]
        y = cross.loc[model].reindex(s.index)
        for score in cols:
            for outcome in ['loss_f1', 'loss_auc', 'fpr', 'recall', 'loss_ba']:
                rho, p = spearmanr(s[score], y[outcome])
                rows.append([model, view, score, outcome, rho, p])
corr = pd.DataFrame(rows, columns=['model', 'view', 'score', 'outcome', 'rho', 'p'])
corr.to_csv(W + 'correlations.csv', index=False)

# Removal comparisons on seed-averaged F1 of the twelve pairs
removal = pd.read_csv(W + 'removal.csv')
follow = pd.read_csv(W + 'ablation.csv')
base = res[res.source != res.target].assign(method='all36')
f1 = pd.concat([base, removal, follow]).groupby(KEYS + ['method'])['f1'].mean().unstack('method')
main, extra = [], []
for m in MEASURES:
    main += [(m, 'all36'), (m, 'random')]
    extra += [(m, 'importance_only'), ('drift_only_' + m, 'all36'), ('drift_only_' + m, 'random')]
extra += [('importance_only', 'all36'), ('importance_only', 'random')]

def holm(p):
    order = p.sort_values(kind='stable').index
    running, out = 0.0, {}
    for i, key in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[key]))
        out[key] = running
    return pd.Series(out)

tables = []
for family, pairs in [('main', main), ('follow-up', extra)]:
    rows = []
    for model in MODELS:
        t = f1.loc[model]
        for first, second in pairs:
            diff = t[first] - t[second]
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            rows.append([family, model, first, second, diff.mean(), p])
    table = pd.DataFrame(rows, columns=['family', 'model', 'first', 'second', 'mean_difference', 'p'])
    table['holm_p'] = holm(table['p'])
    tables.append(table)
pd.concat(tables).to_csv(W + 'wilcoxon.csv', index=False)

fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharey=True)
for i, model in enumerate(MODELS):
    s = scores.loc[(model, 'natural')]
    y = cross.loc[model, 'loss_f1'].reindex(s.index)
    iot = [('IoT' in a and 'IoT' in b) or ('BoT' in a and 'ToN' in b) or ('ToN' in a and 'BoT' in b) for a, b in s.index]
    for j, m in enumerate(MEASURES):
        ax = axes[i, j]
        x = s['weighted_' + m]
        ax.scatter(x[[not v for v in iot]], y[[not v for v in iot]], s=22)
        ax.scatter(x[iot], y[iot], marker='^', s=32)
        ax.set_title(f"{model}, {m} (rho = {spearmanr(x, y)[0]:.2f})", fontsize=9)
    axes[i, 0].set_ylabel('Loss in F1')
for ax in axes[1]:
    ax.set_xlabel('Weighted drift score')
plt.tight_layout()
plt.savefig(FIG / 'scatter.pdf')

main_corr = corr[(corr['view'] == 'natural') & corr.score.str.startswith('weighted') & (corr.outcome == 'loss_f1')]
print(main_corr[['model', 'score', 'rho', 'p']].round(3).to_string(index=False))
print()
print(pd.concat(tables).round(3).to_string(index=False))
