# Label-free drift and cross-network failure of IoT intrusion detectors

Code for the study *Can Label-Free Feature Drift Predict Cross-Network Failure of
Flow-Based Intrusion Detectors?* by Owusu Afriyie Reuben (MPhil Information
Technology, KNUST).

The study asks whether Kolmogorov-Smirnov, Jensen-Shannon and Wasserstein drift,
computed without target labels, can predict how much a detector loses on a new
network, and whether removing drifting features helps.

## Data

The data are not included. These are third-party Parquet copies of the NetFlow v2
datasets on Kaggle; check the licence on each page before use.

- https://www.kaggle.com/datasets/dhoogla/nfbotiotv2
- https://www.kaggle.com/datasets/dhoogla/nfcsecicids2018v2
- https://www.kaggle.com/datasets/dhoogla/nftoniotv2
- https://www.kaggle.com/datasets/dhoogla/nfunswnb15v2

## Run on Kaggle

1. Create a CPU notebook and attach the four datasets with **Add Input**.
2. Turn internet on, then run:

```
!git clone https://github.com/AfriyieReuben/label-free-drift-ids.git
%cd label-free-drift-ids
!python run_all.py
```

Elsewhere, install `requirements.txt` and set `DATA_DIR` to the folder holding the
four Parquet files. The original run used Python 3.13.18 on 4 CPU cores and 33.7 GB RAM.

## Steps

| Script | What it does | Output |
|---|---|---|
| `src/01_sample.py` | 50,000 benign and 50,000 attack flows per dataset, seeds 0-2 | samples |
| `src/02_baseline.py` | Extra Trees and LightGBM, within and across datasets | `results.csv`, `importance.csv` |
| `src/03_drift.py` | Per-feature drift | `drift.csv` |
| `src/04_removal.py` | Remove 9 features by importance x drift, or at random | `removal.csv` |
| `src/05_followup.py` | Remove by importance alone or drift alone | `ablation.csv` |
| `src/06_statistics.py` | Spearman, Wilcoxon with Holm, figure | `correlations.csv`, `wilcoxon.csv`, `scatter.pdf` |

## Provenance

`notebooks/original_kaggle_run.ipynb` is the notebook as originally run, with its
printed outputs. Steps 01-04 are taken from it with paths made configurable. In
step 05 the notebook pasted the feature lists as encoded strings; the script here
computes them from `importance.csv` and `drift.csv`. Step 06 was written afterwards
to reproduce the statistical analysis.

AI assistance (Claude, Anthropic) was used in writing and organising this code.

## Licence

MIT for the code. The datasets keep their own licences.
