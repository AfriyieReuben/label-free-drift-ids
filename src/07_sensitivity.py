"""Dependence checks (dataset relabelling, leave-one-dataset-out) and removal variability."""
import itertools
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

W = os.environ.get("OUT_DIR", "results") + "/"
res = pd.read_csv(W + 'results.csv')
res['ba'] = (res.recall + 1 - res.fpr) / 2
mean = res.groupby(['model', 'source', 'target'])[['f1', 'ba']].mean()
names = sorted(res.source.unique())
pairs = [(s, t) for s in names for t in names if s != t]

imp = pd.read_csv(W + 'importance.csv')
d = pd.read_csv(W + 'drift.csv')
d = d[(d['view'] == 'natural') & (d.source != d.target)].merge(imp, on=['seed', 'source', 'feature'])
rows = []
for measure in ['ks', 'js', 'wasserstein']:
    d['score'] = d[measure] * d['importance']
    score = d.groupby(['seed', 'model', 'source', 'target'])['score'].sum().groupby(['model', 'source', 'target']).mean()
    for model in ['ExtraTrees', 'LightGBM']:
        x = score.loc[model].to_dict()
        for outcome in ['f1', 'ba']:
            y = {(s, t): mean.loc[(model, s, s), outcome] - mean.loc[(model, s, t), outcome] for s, t in pairs}
            yy = [y[p] for p in pairs]
            rho = spearmanr([x[p] for p in pairs], yy)[0]
            null = []
            for order in itertools.permutations(names):
                new = dict(zip(names, order))
                null.append(spearmanr([x[(new[s], new[t])] for s, t in pairs], yy)[0])
            p_perm = np.mean(np.abs(null) >= abs(rho) - 1e-12)
            left = []
            for name in names:
                keep = [p for p in pairs if name not in p]
                left.append(spearmanr([x[p] for p in keep], [y[p] for p in keep])[0])
            rows.append([model, measure, outcome, rho, p_perm, min(left), max(left)])
out = pd.DataFrame(rows, columns=['model', 'measure', 'loss_in', 'rho', 'permutation_p', 'loo_min', 'loo_max'])
out.to_csv(W + 'sensitivity.csv', index=False)
print(out.round(3).to_string(index=False))

base = res[res.source != res.target].assign(method='all36')
a = pd.concat([base, pd.read_csv(W + 'removal.csv'), pd.read_csv(W + 'ablation.csv')])
spread = a.groupby(['model', 'method', 'seed']).f1.mean().groupby(['model', 'method']).agg(['mean', 'std'])
per_pair = a.groupby(['model', 'method', 'source', 'target']).f1.mean().unstack('method')
for method in per_pair.columns:
    diff = per_pair[method] - per_pair['all36']
    for model in ['ExtraTrees', 'LightGBM']:
        spread.loc[(model, method), 'better'] = (diff.loc[model] > 0.01).sum()
        spread.loc[(model, method), 'worse'] = (diff.loc[model] < -0.01).sum()
spread.to_csv(W + 'variability.csv')
print(spread.round(3).to_string())
