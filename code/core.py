"""Shared protocol for Milestone 4 experiments.

Key design decisions, all traceable to the Milestone 2 feedback:
  * Split by track_id GROUP (all records for a track stay together) rather than
    keeping one arbitrary first occurrence. Preserves multi-genre assignments.
  * Artist target encoding is a sklearn transformer fitted INSIDE each CV fold,
    so hyperparameter search cannot leak encoded target information.
  * One untouched test set, fixed before any tuning; the Milestone 2
    exploratory split is discarded.
"""
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, KFold

def _find_csv():
    """Locate the Kaggle dataset.csv without hard-coding anyone's paths.

    Checked in order: $SPOTIFY_CSV, the directory holding this file, the
    repository root, and the current working directory. Kaggle notebooks
    mount it under /kaggle/input/, so that is checked too.
    """
    import os, glob
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get('SPOTIFY_CSV'),
             os.path.join(here, 'dataset.csv'),
             os.path.join(here, '..', 'dataset.csv'),
             'dataset.csv']
    cands += glob.glob('/kaggle/input/*/dataset.csv')
    for c in cands:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    raise FileNotFoundError(
        "dataset.csv not found. Download it from "
        "https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset "
        "and put it next to core.py, or set SPOTIFY_CSV=/path/to/dataset.csv")


CSV = None          # resolved lazily by load(), so importing never fails
SEED = 20261203

AUDIO = ['danceability','energy','key','loudness','mode','speechiness',
         'acousticness','instrumentalness','liveness','valence','tempo',
         'time_signature','duration_ms','explicit']


def song_key(d):
    """One id per SONG, not per Spotify release.

    The same recording is often released under several track_ids (single,
    album, compilation, remaster). Those copies share artist and title, so
    grouping only by track_id still lets a song sit on both sides of a split.
    Key = lowercased artists + title with bracketed tags and ' - ...' suffixes
    removed (feat., Remastered, Radio Edit). This merges slightly more than
    strictly needed, which only makes the split stricter.
    """
    import re
    def norm(s):
        s = re.sub(r'\s*[\(\[].*?[\)\]]', '', s)
        s = re.sub(r'\s+-\s+.*$', '', s)
        return re.sub(r'\s+', ' ', s).strip()
    t = d['track_name'].str.lower().str.strip().map(norm)
    return d['artists'].str.lower().str.strip() + '||' + t


def load():
    global CSV
    if CSV is None:
        CSV = _find_csv()
    d = pd.read_csv(CSV).drop(columns=['Unnamed: 0'])
    d = d.dropna(subset=['artists','track_name'])          # 1 incomplete record
    d['explicit'] = d['explicit'].astype(int)
    d['song_id'] = song_key(d)
    return d.reset_index(drop=True)


def holdout(d, test_size=0.2, seed=SEED):
    """One untouched test set, grouped by track_id."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(d, groups=d.song_id))
    return d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)


class ArtistTargetEncoder(BaseEstimator, TransformerMixin):
    """Cross-fitted smoothed target encoding of the artists field.

    Collaborations are semicolon-delimited; a track's encoding is the mean of
    its contributing artists' encodings (the explode() idea from the EDA
    notebook reviewed in Milestone 2). Smoothing shrinks rare artists toward
    the global mean:  (n*mean_a + m*prior) / (n + m).

    CROSS-FITTING. A naive implementation computes one map from all training
    rows and applies it to those same rows, so every training row's encoding
    contains its own target. That does not leak into the test score, but it
    makes the encoded column cleaner in training than it can ever be at
    predict time, so the model over-relies on it and its permutation
    importance is overstated. `fit_transform` therefore produces out-of-fold
    encodings (GroupKFold on track_id where available, so a repeated track
    cannot encode itself through its duplicate), while `transform` on unseen
    data uses the map fitted on all training rows. This mirrors what
    sklearn's own TargetEncoder does.
    """
    def __init__(self, m=10.0, n_folds=5, seed=SEED):
        self.m = m
        self.n_folds = n_folds
        self.seed = seed

    @staticmethod
    def _split(s):
        return s.fillna('').astype(str).str.split(';')

    def _build_map(self, X, y):
        y = np.asarray(y, float)
        parts = self._split(X['artists'])
        long = pd.DataFrame({'a': parts.explode().str.strip(),
                             'y': np.repeat(y, parts.str.len().values)})
        g = long.groupby('a')['y'].agg(['sum', 'count'])
        prior = y.mean()
        return ((g['sum'] + self.m * prior) / (g['count'] + self.m)).to_dict(), prior

    def _apply(self, X, mapping, prior):
        parts = self._split(X['artists'])
        idx = np.repeat(np.arange(len(parts)), parts.str.len().values)
        vals = pd.Series(parts.explode().str.strip().map(mapping).values)
        enc = vals.groupby(idx).mean().reindex(range(len(parts)))
        seen = vals.notna().groupby(idx).mean().reindex(range(len(parts)))
        return np.c_[enc.fillna(prior).values, seen.fillna(0).values]

    def fit(self, X, y):
        self.map_, self.prior_ = self._build_map(X, y)
        return self

    def fit_transform(self, X, y=None, **kw):
        self.fit(X, y)
        X = X.reset_index(drop=True)
        y = np.asarray(y, float)
        out = np.zeros((len(X), 2))
        gcol = 'song_id' if 'song_id' in X.columns else 'track_id'
        groups = X[gcol] if gcol in X.columns else pd.Series(np.arange(len(X)))
        splitter = (GroupKFold(self.n_folds).split(X, y, groups=groups)
                    if gcol in X.columns
                    else KFold(self.n_folds, shuffle=True,
                               random_state=self.seed).split(X))
        for i_fit, i_app in splitter:
            mp, pr = self._build_map(X.iloc[i_fit], y[i_fit])
            out[i_app] = self._apply(X.iloc[i_app], mp, pr)
        return out

    def transform(self, X):
        return self._apply(X, self.map_, self.prior_)

    def get_feature_names_out(self, names=None):
        return np.array(['artist_te', 'artist_seen_frac'])


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    resid = y - p
    ss = ((y - y.mean()) ** 2).sum()
    return {'RMSE': float(np.sqrt((resid ** 2).mean())),
            'MAE':  float(np.abs(resid).mean()),
            'R2':   float(1 - (resid ** 2).sum() / ss)}
