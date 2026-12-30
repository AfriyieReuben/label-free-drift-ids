"""Draw balanced samples (seeds 0, 1, 2) from the four datasets."""
import os
from pathlib import Path
DATA = os.environ.get("DATA_DIR", "/kaggle/input")
W = os.environ.get("OUT_DIR", "results") + "/"
Path(W).mkdir(parents=True, exist_ok=True)
import gc, glob
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

N = int(os.environ.get('SAMPLE_N', 50000))                     # rows per class (normal and attack) in each sample
SEEDS = [0, 1, 2]              # three repeat samples
DROP = ['L4_SRC_PORT', 'L4_DST_PORT', 'DNS_QUERY_ID']

for path in sorted(glob.glob(f'{DATA}/**/*.parquet', recursive=True)):
    name = path.split('/')[-1].replace('.parquet', '')
    labels = pd.read_parquet(path, columns=['Label'])['Label'].to_numpy()

    picks = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        chosen = [rng.choice(np.flatnonzero(labels == c), N, replace=False) for c in (0, 1)]
        picks[seed] = np.sort(np.concatenate(chosen))
    wanted = np.unique(np.concatenate(list(picks.values())))
    del labels
    gc.collect()

    file = pq.ParquetFile(path)
    columns = [c for c in file.schema_arrow.names if c not in DROP]
    parts, start = [], 0
    for batch in file.iter_batches(batch_size=250000, columns=columns):   # small pieces save memory
        end = start + batch.num_rows
        here = wanted[(wanted >= start) & (wanted < end)] - start
        if len(here) > 0:
            parts.append(batch.take(pa.array(here)).to_pandas())
        start = end
    data = pd.concat(parts, ignore_index=True)

    for seed in SEEDS:
        sample = data.iloc[np.searchsorted(wanted, picks[seed])]
        sample.to_parquet(f'{W}{name}_seed{seed}.parquet', index=False)

    numbers = sample.select_dtypes('number')
    print(name, "| sample:", sample.shape,
          "| attacks:", int(sample['Label'].sum()),
          "| infinite values:", int(np.isinf(numbers).sum().sum()))
    del data, sample, parts
    gc.collect()

print("Done")
