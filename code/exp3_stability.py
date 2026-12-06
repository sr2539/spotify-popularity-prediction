"""Experiment 3 — uncertainty across repeated grouped splits, and permutation
importance by feature group.

Milestone 2 reported numbers from one favourable random split. The feedback
asked for uncertainty estimates across repeated group-based splits, and for
permutation importance rather than a single nested sequence of R^2 gains.
"""
import json, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
import core

SEED = core.SEED
N_REPEATS = 5


def pre(groups=('audio', 'genre', 'artist')):
    parts = []
    if 'audio' in groups:
        parts.append(('aud', StandardScaler(), core.AUDIO))
    if 'genre' in groups:
        parts.append(('gen', OneHotEncoder(handle_unknown='ignore',
                                           sparse_output=False), ['track_genre']))
    if 'artist' in groups:
        parts.append(('art', Pipeline([('te', core.ArtistTargetEncoder(m=10.0)),
                                       ('sc', StandardScaler())]), ['artists','track_id','song_id']))
    return ColumnTransformer(parts)


def main():
    hp = json.load(open('best_params.json'))['HistGB']
    d = core.load()
    SUBS = [('audio',), ('genre',), ('artist',), ('audio', 'genre'),
            ('audio', 'artist'), ('genre', 'artist'),
            ('audio', 'genre', 'artist')]

    # ---- repeated grouped splits -----------------------------------------
    recs = []
    gss = GroupShuffleSplit(n_splits=N_REPEATS, test_size=0.2, random_state=SEED)
    for rep, (i_tr, i_te) in enumerate(gss.split(d, groups=d.song_id)):
        tr, te = d.iloc[i_tr], d.iloc[i_te]
        for sub in SUBS:
            p = Pipeline([('pre', pre(sub)),
                          ('m', HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, **hp))])
            p.fit(tr, tr.popularity.values)
            m = core.metrics(te.popularity.values, p.predict(te))
            recs.append(dict(rep=rep, features='+'.join(sub), **m))
            print(f'  rep{rep} {"+".join(sub):22s} R2={m["R2"]:.4f} '
                  f'RMSE={m["RMSE"]:.3f}', flush=True)

    r = pd.DataFrame(recs)
    agg = (r.groupby('features')[['R2', 'RMSE', 'MAE']]
             .agg(['mean', 'std']).round(4))
    print('\nAcross %d grouped splits:' % N_REPEATS, flush=True)
    print(agg.to_string(), flush=True)
    r.to_csv('exp3_repeats_raw.csv', index=False)
    agg.to_csv('exp3_repeats_summary.csv')

    # ---- grouped permutation importance on the main holdout --------------
    tr, te = core.holdout(d)
    full = Pipeline([('pre', pre()),
                     ('m', HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, **hp))])
    full.fit(tr, tr.popularity.values)
    base = core.metrics(te.popularity.values, full.predict(te))['RMSE']

    rng = np.random.RandomState(SEED)
    BLOCKS = {'audio': core.AUDIO, 'genre': ['track_genre'], 'artist': ['artists']}
    imp = []
    for blk, cols in BLOCKS.items():
        for rep in range(5):
            sh = te.copy()
            perm = rng.permutation(len(sh))
            for c in cols:
                sh[c] = sh[c].values[perm]          # permute the block jointly
            rmse = core.metrics(te.popularity.values, full.predict(sh))['RMSE']
            imp.append(dict(block=blk, rep=rep, rmse=rmse, delta=rmse - base))
    I = pd.DataFrame(imp)
    s = I.groupby('block')['delta'].agg(['mean', 'std']).round(4)
    print(f'\nGrouped permutation importance (baseline RMSE {base:.3f}):', flush=True)
    print(s.to_string(), flush=True)
    I.to_csv('exp3_permimp_raw.csv', index=False)
    s.to_csv('exp3_permimp_summary.csv')
    print('\nwrote exp3_* files', flush=True)


if __name__ == '__main__':
    main()
