"""Per-feature drift (KS, JS, Wasserstein). Writes drift.csv. Target labels are not used for the natural view."""
import os
from pathlib import Path
DATA = os.environ.get("DATA_DIR", "/kaggle/input")
W = os.environ.get("OUT_DIR", "results") + "/"
Path(W).mkdir(parents=True, exist_ok=True)
import glob
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import ks_2samp, wasserstein_distance
from scipy.spatial.distance import jensenshannon
from sklearn.model_selection import train_test_split

NAMES = ['NF-BoT-IoT-V2', 'NF-CSE-CIC-IDS2018-V2', 'NF-ToN-IoT-V2', 'NF-UNSW-NB15-V2']
SEEDS = [0, 1, 2]
NOT_FEATURES = ['Label', 'Attack', 'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES']
SIZE = int(os.environ.get('DRIFT_N', 30000))                             # flows drawn from each target

def clean(d):
    X = d.drop(columns=NOT_FEATURES, errors='ignore').astype('float64')
    return X[sorted(X.columns)].clip(-1e15, 1e15).astype('float32')

# Random target traffic, drawn WITHOUT reading any labels
features = list(clean(pd.read_parquet(W + 'NF-UNSW-NB15-V2_seed0.parquet')).columns)
natural = {}
for name in NAMES:
    file = pq.ParquetFile(glob.glob(f'{DATA}/**/{name}.parquet', recursive=True)[0])
    picks = {s: np.sort(np.random.default_rng(100 + s).choice(file.metadata.num_rows, SIZE, replace=False)) for s in SEEDS}
    wanted = np.unique(np.concatenate(list(picks.values())))
    parts, start = [], 0
    for batch in file.iter_batches(batch_size=250000, columns=features):
        end = start + batch.num_rows
        here = wanted[(wanted >= start) & (wanted < end)] - start
        if len(here) > 0:
            parts.append(batch.take(pa.array(here)).to_pandas())
        start = end
    data = clean(pd.concat(parts, ignore_index=True))
    natural[name] = {s: data.iloc[np.searchsorted(wanted, picks[s])] for s in SEEDS}
    print("sampled", name)

def drift(a, b):
    ks = ks_2samp(a, b).statistic
    a = np.sign(a) * np.log1p(np.abs(a))          # log scale for very large values
    b = np.sign(b) * np.log1p(np.abs(b))
    low, high = min(a.min(), b.min()), max(a.max(), b.max())
    if high == low:
        return ks, 0.0, 0.0
    p = np.histogram(a, bins=50, range=(low, high))[0]
    q = np.histogram(b, bins=50, range=(low, high))[0]
    js = float(np.nan_to_num(jensenshannon(p, q, base=2)))
    return ks, js, wasserstein_distance(a, b) / (high - low)

rows = []
for seed in SEEDS:
    train, test = {}, {}
    for name in NAMES:
        d = pd.read_parquet(f'{W}{name}_seed{seed}.parquet')
        train[name], test[name] = train_test_split(clean(d), test_size=0.3, stratify=d['Label'], random_state=seed)

    for source in NAMES:
        for target in NAMES:
            for view, other in [('natural', natural[target][seed]), ('balanced', test[target])]:
                for f in features:
                    ks, js, w = drift(train[source][f].to_numpy('float64'), other[f].to_numpy('float64'))
                    rows.append([seed, view, source, target, f, ks, js, w])
        print("finished: seed", seed, "source", source)

out = pd.DataFrame(rows, columns=['seed', 'view', 'source', 'target', 'feature', 'ks', 'js', 'wasserstein'])
out.to_csv(W + 'drift.csv', index=False)
print("Done. Rows:", len(out), "| missing:", int(out.isna().sum().sum()))
print(out.groupby('view')[['ks', 'js', 'wasserstein']].mean().round(3))
