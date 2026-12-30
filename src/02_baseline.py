"""Train on each dataset, test on all four. Writes results.csv and importance.csv."""
import os
from pathlib import Path
DATA = os.environ.get("DATA_DIR", "/kaggle/input")
W = os.environ.get("OUT_DIR", "results") + "/"
Path(W).mkdir(parents=True, exist_ok=True)
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

NAMES = ['NF-BoT-IoT-V2', 'NF-CSE-CIC-IDS2018-V2', 'NF-ToN-IoT-V2', 'NF-UNSW-NB15-V2']
SEEDS = [0, 1, 2]
NOT_FEATURES = ['Label', 'Attack', 'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES']
results, importances = [], []

for seed in SEEDS:
    train, test = {}, {}
    for name in NAMES:
        d = pd.read_parquet(f'{W}{name}_seed{seed}.parquet')
        X = d.drop(columns=NOT_FEATURES).astype('float64')
        X = X[sorted(X.columns)]                      # same column order in every dataset
        too_big = int((X.abs() > 1e15).sum().sum())
        if too_big:
            print("capped", too_big, "impossible values in", name, "seed", seed)
        X = X.clip(-1e15, 1e15).astype('float32')
        X_tr, X_te, y_tr, y_te = train_test_split(X, d['Label'], test_size=0.3, stratify=d['Label'], random_state=seed)
        train[name], test[name] = (X_tr, y_tr), (X_te, y_te)

    print("seed", seed, "| features used:", X.shape[1])

    for source in NAMES:
        models = {
            'ExtraTrees': ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
            'LightGBM': LGBMClassifier(n_estimators=200, importance_type='gain', random_state=seed, n_jobs=-1, verbose=-1),
        }
        for model_name, model in models.items():
            model.fit(*train[source])
            share = model.feature_importances_ / model.feature_importances_.sum()
            for feature, value in zip(train[source][0].columns, share):
                importances.append([seed, model_name, source, feature, value])

            for target in NAMES:
                X_te, y_te = test[target]
                prob = model.predict_proba(X_te)[:, 1]
                pred = (prob >= 0.5).astype(int)
                fpr = pred[y_te.to_numpy() == 0].mean()
                results.append([seed, model_name, source, target,
                                f1_score(y_te, pred, zero_division=0),
                                precision_score(y_te, pred, zero_division=0),
                                recall_score(y_te, pred), fpr,
                                roc_auc_score(y_te, prob)])
            print("finished: seed", seed, model_name, "trained on", source)

results = pd.DataFrame(results, columns=['seed', 'model', 'source', 'target', 'f1', 'precision', 'recall', 'fpr', 'auc'])
results.to_csv(W + 'results.csv', index=False)
pd.DataFrame(importances, columns=['seed', 'model', 'source', 'feature', 'importance']).to_csv(W + 'importance.csv', index=False)

for model_name in ['ExtraTrees', 'LightGBM']:
    print()
    print(model_name, "- mean F1 (rows = trained on, columns = tested on)")
    part = results[results['model'] == model_name]
    table = part.pivot_table(index='source', columns='target', values='f1')
    table.index = table.columns = ['BoT', 'CIC', 'ToN', 'UNSW']
    print(table.round(3).to_string())
