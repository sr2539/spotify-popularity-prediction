"""Experiment 0 — how much does the naive row-level split inflate results?

This is the motivating number for the whole project. Identical model, identical
features, identical test fraction; only the splitting rule changes.

  naive   - sklearn train_test_split over rows (what every reviewed notebook does)
  grouped - GroupShuffleSplit on track_id (no recording spans the split)

Reported on both the full naive test set and, within it, the subset of rows
whose track_id also appears in training versus the subset that does not.
"""
import numpy as np, pandas as pd, json
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split, GroupShuffleSplit
import core

SEED = core.SEED
HP = dict(learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=20, max_iter=300)


def pre():
    return ColumnTransformer([
        ('aud', StandardScaler(), core.AUDIO),
        ('gen', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['track_genre']),
        ('art', Pipeline([('te', core.ArtistTargetEncoder(m=10.0)),
                          ('sc', StandardScaler())]), ['artists','track_id','song_id']),
    ])


def fit_eval(tr, te):
    p = Pipeline([('pre', pre()),
                  ('m', HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, **HP))])
    p.fit(tr, tr.popularity.values)
    return p, core.metrics(te.popularity.values, p.predict(te))


def main():
    d = core.load()
    out = {}

    # ---- naive row-level split -------------------------------------------
    tr, te = train_test_split(d, test_size=0.2, random_state=SEED)
    seen = te.song_id.isin(set(tr.song_id))
    print(f'naive split: {seen.mean():.1%} of test rows share a track_id with train',
          flush=True)
    model, m_all = fit_eval(tr, te)
    pred = model.predict(te)
    m_seen = core.metrics(te.popularity.values[seen.values], pred[seen.values])
    m_unseen = core.metrics(te.popularity.values[~seen.values], pred[~seen.values])
    out['naive_all'] = m_all
    out['naive_seen_ids'] = m_seen
    out['naive_unseen_ids'] = m_unseen
    out['naive_leak_fraction'] = float(seen.mean())

    # ---- grouped split ----------------------------------------------------
    gtr, gte = core.holdout(d)
    _, m_grp = fit_eval(gtr, gte)
    out['grouped'] = m_grp
    out['grouped_leak_fraction'] = float(gte.song_id.isin(set(gtr.song_id)).mean())
    # the earlier protocol: grouped by track_id only, for comparison
    from sklearn.model_selection import GroupShuffleSplit
    i_tr, i_te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(d, groups=d.track_id))
    ttr, tte = d.iloc[i_tr].reset_index(drop=True), d.iloc[i_te].reset_index(drop=True)
    _, m_trk = fit_eval(ttr, tte)
    out['grouped_by_track_id'] = m_trk
    out['track_split_song_leak_fraction'] = float(tte.song_id.isin(set(ttr.song_id)).mean())

    print('\n%-34s %8s %8s %8s' % ('', 'R2', 'RMSE', 'MAE'), flush=True)
    for k in ['naive_all', 'naive_seen_ids', 'naive_unseen_ids', 'grouped_by_track_id', 'grouped']:
        v = out[k]
        print('%-34s %8.4f %8.3f %8.3f' % (k, v['R2'], v['RMSE'], v['MAE']), flush=True)

    infl = out['naive_all']['R2'] - out['grouped']['R2']
    print(f"\nR2 inflation from the naive split: {infl:+.4f}", flush=True)
    out['r2_inflation'] = float(infl)
    json.dump(out, open('exp0_splitgap.json', 'w'), indent=2)
    print('wrote exp0_splitgap.json', flush=True)


if __name__ == '__main__':
    main()
