# What Predicts Spotify Track Popularity, and Why Published Estimates Are Too High

DS 675 Machine Learning — Mini-Project (Milestone 4), NJIT

**Dataset:** [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (114,000 tracks, 21 columns)

---

## Summary

Every public notebook on this dataset splits the data by row. That leaks in two
ways. Only 89,741 of the 114,000 `track_id` values are unique, because a track
sampled into two genres appears twice. And 6,248 songs are released under more
than one `track_id` (single, album, compilation, remaster), so even a split by
`track_id` puts the same song on both sides. We split by **song** (artist plus
title), measure what the shortcuts cost, then ask where the predictable signal
actually lives.

| Finding | Result |
|---|---|
| Same HistGB model: split by row → by `track_id` → by song | R² **0.593 → 0.529 → 0.445** |
| Inflation from a split by row, against a split by song | **+0.148** |
| Test rows whose song is still in training under a split by `track_id` | **21.3%** |
| Best model, chosen by CV (HistGB) | **R² 0.442** on the untouched test set |
| Artist alone vs genre alone vs audio alone (HistGB, mean of 5 splits) | **0.403** / 0.249 / 0.086 |
| Audio added to genre and artist (mean of 5 splits) | 0.452 → 0.453, nothing |
| Importance of artist by permutation / SHAP | **8.8×** genre / **78%** of total |
| Zero-popularity gate classifier | ROC-AUC **0.912** |
| Hurdle vs direct regression | MAE **−0.071 in 5/5 splits**; R²/RMSE within noise |
| Zeros that are a spare release of a song popular elsewhere | **40%** (median popularity of the popular copy 60.5) |

## Protocol

**Splitting by song.** `song_id` = lowercased artists plus title, with bracketed
tags and ` - ...` suffixes removed (feat., Remastered, Radio Edit). It is used
for the test split (`GroupShuffleSplit`), every CV fold (`GroupKFold`) and the
artist encoding's cross fitting. Verified zero shared songs and zero shared
`track_id`s between train and test. The key merges a few more rows than
strictly needed, which only makes the split stricter.

**Why it matters.** Under a split by `track_id`, the trees used the audio values
as a fingerprint for recordings that sat in training under another ID. Audio
alone scored R² 0.233 that way. Split by song, it scores 0.079.

**Cross fitted artist target encoding.** A naive encoder builds one map from all
training rows and applies it to those same rows, so each training row's
encoding contains its own target. `fit_transform` therefore produces out of fold
encodings grouped by song, while `transform` on new data uses the full map, the
same approach as scikit-learn's `TargetEncoder`.

**Early stopping disabled.** `HistGradientBoostingRegressor` turns it on by
default above 10k rows and holds out a *random* validation fraction, ignoring
the grouping. In a project about grouped splitting that is self-defeating.

**Model selection** is by cross validated RMSE (HistGB 16.252, RandomForest
16.343, Ridge 16.689), never by test score. One test set is fixed before any
tuning and used only for final numbers.

## Comparison with the Kaggle notebooks, on their own tasks

| Notebook and task | Split by row (as published) | Split by song |
|---|---|---|
| Genre Predictor, decision tree, 114 genres | 0.9989 with the row index, 0.2113 without it | |
| Song Popularity, popular = over 50, random forest | F1 0.612 on the popular class | F1 0.476 |
| ANN, hit = above the median (35), audio only | test accuracy 0.679 | test accuracy 0.633 |

The Song Popularity notebook's own formula gives 0.949 and 0.863, matching its
reported "94% and 85%", but those describe the "not popular" class.

## Other models and explanations

- **Feed forward network** (`MLPRegressor`, tuned with GroupKFold by song):
  test R² 0.424, behind HistGB. Deeper networks did worse in CV. Training
  stopped at 60 passes, so this is a lower bound.
- **SHAP** on the HistGB model, summed by group: artist 78%, genre 12%, audio 11%.

## Running it

Download `dataset.csv` from the [Kaggle page](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
and drop it in `code/`. The scripts also check the repository root, the working
directory, `/kaggle/input/*/`, and `$SPOTIFY_CSV`.

Run from inside `results/`, so every output lands there:

```bash
pip install -r requirements.txt
cd results
python ../code/exp1_featuregroups.py   # writes best_params.json, run FIRST
python ../code/exp0_splitgap.py
python ../code/exp2_hurdle.py
python ../code/exp3_stability.py
python ../code/exp4_hurdle_repeats.py
python ../code/exp5_extras.py          # Kaggle reruns, MLP, SHAP
python ../code/exp6_zero_versions.py
python ../code/make_figs.py
```

Seed 20261203 throughout. The full suite takes roughly 75 minutes on 2 cores.

## Layout

```
code/      experiment scripts; core.py holds song_id, the split, encoder and metrics
results/   every CSV/JSON the scripts emit, plus the four report figures
```

| Script | What it tests |
|---|---|
| `exp0_splitgap.py` | Split by row vs by `track_id` vs by song, same model |
| `exp1_featuregroups.py` | All 7 combinations of audio, genre and artist; tuning and model choice |
| `exp2_hurdle.py` | Three ways to handle the zeros, and the zero classifier |
| `exp3_stability.py` | Five repeated splits, and permutation importance |
| `exp4_hurdle_repeats.py` | Hurdle vs direct regression on five splits |
| `exp5_extras.py` | Kaggle notebooks' own tasks, MLP, SHAP |
| `exp6_zero_versions.py` | How many zeros are spare releases of popular songs |

## A note on method

Earlier versions of this repo split by `track_id`, which still let the same song
cross the split under a different ID. Every number moved when that was fixed:
the leak grew (+0.059 → +0.148), the honest score fell (0.541 → 0.442), and
audio's apparent value mostly disappeared. Artist stays the dominant signal
under every split, model and importance method we tried. The repository keeps
only the corrected numbers.
