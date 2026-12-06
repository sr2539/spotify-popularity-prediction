# What Predicts Spotify Track Popularity, and Why Published Estimates Are Too High

DS 675 Machine Learning — Mini-Project (Milestone 4), NJIT

**Dataset:** [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (114,000 tracks, 21 columns)

---

## Summary

Every public notebook on this dataset splits the data by row. Only 89,741 of the
114,000 `track_id` values are unique — a track sampled into two genres appears
twice with identical audio features — so a row-level split puts the same
recording on both sides of the partition. We quantify what that costs, then ask
where the predictable signal actually lives.

| Finding | Result |
|---|---|
| Naive row-level split vs grouped split on `track_id` | R² **0.597 → 0.538** (inflation **+0.059**) |
| Test rows whose `track_id` also appears in training | **31.6%** |
| Best model under a clean protocol (RandomForest, chosen by CV) | **R² 0.541** |
| Artist alone vs audio alone vs genre alone (HistGB) | **0.469** / 0.233 / 0.247 |
| Permutation importance, artist vs genre | **5.2×** |
| Zero-popularity gate classifier | ROC-AUC **0.938** |
| Hurdle vs direct regression | MAE **−0.186 in 5/5 splits**; R²/RMSE indistinguishable from noise |

## Protocol

Three choices make the comparisons valid, and each one changed the numbers.

**Grouped splitting.** `GroupShuffleSplit` on `track_id`, so no recording spans
the split. Verified zero overlap.

**Cross-fitted artist target encoding.** A naive encoder computes one map from
all training rows and applies it to those same rows, so every training row's
encoding contains its own target. That does not leak into the test score, but it
makes the feature cleaner in training (r = 0.738 with the target) than at
prediction time (r = 0.671), so the model over-relies on it. `fit_transform`
produces out-of-fold encodings under `GroupKFold` (r = 0.643, conservative).
Before this fix, artist's permutation importance read 11× genre rather than 5.2×.

**Early stopping disabled.** `HistGradientBoostingRegressor` enables it by
default above 10k rows and holds out a *random* validation fraction, not grouped
by track. In a project about grouped splitting that is self-defeating.

Model selection is by cross-validated RMSE (RandomForest 15.881, HistGB 15.983,
Ridge 16.681), not by test score.

## Running it

Download `dataset.csv` from the [Kaggle page](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
and drop it in `code/`. The scripts also check the repository root, the working
directory, `/kaggle/input/*/`, and `$SPOTIFY_CSV` if you prefer to keep it
elsewhere.

```bash
pip install -r requirements.txt
python code/exp1_featuregroups.py   # writes best_params.json — run FIRST
python code/exp0_splitgap.py
python code/exp2_hurdle.py
python code/exp3_stability.py
python code/exp4_hurdle_repeats.py
python code/make_figs.py
```

`exp1` must run first: it writes the tuned hyperparameters the others reuse.
Seed 20261203 throughout. Full suite is roughly 45 minutes on 2 cores.

## Layout

```
code/      experiment scripts; core.py holds the split, encoder and metrics
results/   every CSV/JSON the scripts emit, plus the four report figures
```

## A note on method

Three results in earlier drafts — the size of the leakage effect, the magnitude
of artist importance, and the hurdle model's advantage — were each overstated by
an evaluation shortcut, and each shrank when the shortcut was removed. The
direction of every conclusion survived; the magnitudes did not. The repository
keeps the corrected numbers only; the report says where each one moved.
