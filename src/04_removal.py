"""Importance x drift removal and random control. Writes removal.csv."""
import os
from pathlib import Path
DATA = os.environ.get("DATA_DIR", "/kaggle/input")
W = os.environ.get("OUT_DIR", "results") + "/"
Path(W).mkdir(parents=True, exist_ok=True)
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

NAMES = ['NF-BoT-IoT-V2', 'NF-CSE-CIC-IDS2018-V2', 'NF-ToN-IoT-V2', 'NF-UNSW-NB15-V2']
SEEDS = [0, 1, 2]
NOT_FEATURES = ['Label', 'Attack', 'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES']
REMOVE = 9                                   # a quarter of the 36 features

drift = pd.read_csv(W + 'drift.csv')
drift = drift[drift['view'] == 'natural']    # drift computed without target labels
imp = pd.read_csv(W + 'importance.csv')
rows = []

def clean(d):
    X = d.drop(columns=NOT_FEATURES).astype('float64')
    return X[sorted(X.columns)].clip(-1e15, 1e15).astype('float32')

for seed in SEEDS:
    train, test = {}, {}
    for name in NAMES:
        d = pd.read_parquet(f'{W}{name}_seed{seed}.parquet')
        X_tr, X_te, y_tr, y_te = train_test_split(clean(d), d['Label'], test_size=0.3, stratify=d['Label'], random_state=seed)
        train[name], test[name] = (X_tr, y_tr), (X_te, y_te)

    for i, source in enumerate(NAMES):
        X_tr, y_tr = train[source]
        for k, target in enumerate(NAMES):
            if source == target:
                continue
            X_te, y_te = test[target]
            pair = drift[(drift.seed == seed) & (drift.source == source) & (drift.target == target)].set_index('feature')

            for model_name in ['ExtraTrees', 'LightGBM']:
                weight = imp[(imp.seed == seed) & (imp.model == model_name) & (imp.source == source)].set_index('feature')['importance']
                removed = {m: list((weight * pair[m]).sort_values(ascending=False, kind='stable').index[:REMOVE])
                           for m in ['ks', 'js', 'wasserstein']}
                rng = np.random.default_rng([seed, i, k])          # control: remove features at random
                removed['random'] = list(rng.choice(list(X_tr.columns), REMOVE, replace=False))

                for method, drop in removed.items():
                    if model_name == 'ExtraTrees':
                        model = ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
                    else:
                        model = LGBMClassifier(n_estimators=200, random_state=seed, n_jobs=-1, verbose=-1)
                    model.fit(X_tr.drop(columns=drop), y_tr)
                    prob = model.predict_proba(X_te.drop(columns=drop))[:, 1]
                    pred = (prob >= 0.5).astype(int)
                    rows.append([seed, model_name, source, target, method,
                                 f1_score(y_te, pred, zero_division=0),
                                 recall_score(y_te, pred),
                                 pred[y_te.to_numpy() == 0].mean(),
                                 roc_auc_score(y_te, prob),
                                 ';'.join(drop)])

        out = pd.DataFrame(rows, columns=['seed', 'model', 'source', 'target', 'method', 'f1', 'recall', 'fpr', 'auc', 'removed'])
        out.to_csv(W + 'removal.csv', index=False)
        print("finished: seed", seed, "trained on", source, "| models done:", len(out), "of 288")

base = pd.read_csv(W + 'results.csv')
base = base[base.source != base.target].assign(method='none (all 36)')
print()
print(pd.concat([base, out]).groupby(['model', 'method'])[['f1', 'recall', 'fpr', 'auc']].mean().round(3).to_string())
