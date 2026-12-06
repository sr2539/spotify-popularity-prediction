"""Experiment 1 — controlled feature-group comparison.

Milestone 2 reported a single nested sequence (audio -> +genre -> +artist) and
read the increments as a decomposition. That is not valid when predictors share
information. Here every one of the 7 non-empty subsets of {audio, genre, artist}
is fitted and evaluated under an identical grouped split and identical learners,
so each group's standalone value and its marginal value given the others are
both visible.

Hyperparameters are tuned once per learner on the full feature set using
GroupKFold inside the training data, then held fixed across feature subsets so
that differences between subsets are attributable to features, not to search
luck. Tuning never sees the test set.
"""
import json, time, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.dummy import DummyRegressor
import core

SEED = core.SEED
rng = np.random.RandomState(SEED)


def make_pre(groups):
    """ColumnTransformer for a given subset of feature groups."""
    parts = []
    if 'audio' in groups:
        parts.append(('aud', StandardScaler(), core.AUDIO))
    if 'genre' in groups:
        parts.append(('gen', OneHotEncoder(handle_unknown='ignore',
                                           sparse_output=False), ['track_genre']))
    if 'artist' in groups:
        parts.append(('art', Pipeline([('te', core.ArtistTargetEncoder(m=10.0)),
                                       ('sc', StandardScaler())]), ['artists','track_id','song_id']))
    return ColumnTransformer(parts, remainder='drop')


LEARNERS = {
    'Ridge': (Ridge(random_state=SEED),
              {'model__alpha': np.logspace(-2, 3, 20)}),
    'RandomForest': (RandomForestRegressor(n_estimators=200, n_jobs=-1,
                                           random_state=SEED),
                     {'model__max_depth': [None, 24],
                      'model__min_samples_leaf': [1, 5],
                      'model__max_features': ['sqrt', 0.3]}),
    'HistGB': (HistGradientBoostingRegressor(random_state=SEED, early_stopping=False),
               {'model__learning_rate': [0.03, 0.06, 0.1, 0.2],
                'model__max_leaf_nodes': [31, 63, 127, 255],
                'model__min_samples_leaf': [20, 50, 100],
                'model__l2_regularization': [0.0, 0.1, 1.0],
                'model__max_iter': [200, 400]}),
}

ALL = ('audio', 'genre', 'artist')
SUBSETS = [('audio',), ('genre',), ('artist',),
           ('audio', 'genre'), ('audio', 'artist'), ('genre', 'artist'), ALL]


def tune(name, tr):
    """Tune on the FULL feature set with GroupKFold inside training data."""
    est, grid = LEARNERS[name]
    pipe = Pipeline([('pre', make_pre(ALL)), ('model', est)])
    n_iter = 1 if name == 'Ridge' else (5 if name == 'RandomForest' else 10)
    if name == 'Ridge':
        from sklearn.model_selection import GridSearchCV
        s = GridSearchCV(pipe, grid, cv=GroupKFold(3),
                         scoring='neg_root_mean_squared_error', n_jobs=1)
    else:
        s = RandomizedSearchCV(pipe, grid, n_iter=n_iter, cv=GroupKFold(3),
                               scoring='neg_root_mean_squared_error',
                               random_state=SEED, n_jobs=1)
    t0 = time.time()
    s.fit(tr, tr.popularity, groups=tr.song_id)
    best = {k.replace('model__', ''): v for k, v in s.best_params_.items()}
    print(f'  tuned {name:13s} cv_rmse={-s.best_score_:.3f} '
          f'({time.time()-t0:.0f}s) {best}', flush=True)
    return s.best_params_, float(-s.best_score_)


def main():
    d = core.load()
    tr, te = core.holdout(d)
    print(f'train {len(tr)}  test {len(te)}  '
          f'overlap ids {len(set(tr.track_id) & set(te.track_id))} songs {len(set(tr.song_id) & set(te.song_id))}', flush=True)

    base = DummyRegressor(strategy='mean').fit(tr[core.AUDIO], tr.popularity)
    rows = [dict(features='-', model='Mean baseline',
                 **core.metrics(te.popularity, base.predict(te[core.AUDIO])))]
    print('  baseline', rows[0], flush=True)

    print('\nTuning on full feature set (GroupKFold inside train):', flush=True)
    tuned = {n: tune(n, tr) for n in LEARNERS}
    best_params = {n: v[0] for n, v in tuned.items()}
    cv_rmse = {n: v[1] for n, v in tuned.items()}
    sel = min(cv_rmse, key=cv_rmse.get)
    print(f'\nModel selected by CV RMSE (not test): {sel} '
          f'({cv_rmse[sel]:.3f}); all = '
          + ', '.join(f'{k} {v:.3f}' for k, v in cv_rmse.items()), flush=True)
    json.dump({'cv_rmse': cv_rmse, 'selected_by_cv': sel},
              open('exp1_model_selection.json', 'w'), indent=2)

    print('\nFeature-subset sweep with fixed hyperparameters:', flush=True)
    for name in LEARNERS:
        est, _ = LEARNERS[name]
        for sub in SUBSETS:
            pipe = Pipeline([('pre', make_pre(sub)), ('model', est)])
            pipe.set_params(**{k: v for k, v in best_params[name].items()})
            t0 = time.time()
            pipe.fit(tr, tr.popularity)
            m = core.metrics(te.popularity, pipe.predict(te))
            rows.append(dict(features='+'.join(sub), model=name, **m))
            print(f'  {name:13s} {"+".join(sub):20s} '
                  f'R2={m["R2"]:.4f} RMSE={m["RMSE"]:.3f} MAE={m["MAE"]:.3f} '
                  f'({time.time()-t0:.0f}s)', flush=True)

    pd.DataFrame(rows).to_csv('exp1_featuregroups.csv', index=False)
    json.dump({k: {kk.replace('model__', ''): (vv.item() if hasattr(vv, 'item') else vv)
                   for kk, vv in v.items()} for k, v in best_params.items()},
              open('best_params.json', 'w'), indent=2)
    print('\nwrote exp1_featuregroups.csv, best_params.json', flush=True)


if __name__ == '__main__':
    main()
