"""Does the hurdle advantage hold across splits, or is it one-split noise?"""
import json, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
import core
SEED = core.SEED
hp = json.load(open('best_params.json'))['HistGB']

def pre():
    return ColumnTransformer([
        ('aud', StandardScaler(), core.AUDIO),
        ('gen', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['track_genre']),
        ('art', Pipeline([('te', core.ArtistTargetEncoder(m=10.0)),
                          ('sc', StandardScaler())]), ['artists','track_id','song_id'])])

d = core.load(); rows = []
for rep, (i_tr, i_te) in enumerate(GroupShuffleSplit(5, test_size=.2, random_state=SEED)
                                   .split(d, groups=d.song_id)):
    tr, te = d.iloc[i_tr], d.iloc[i_te]
    ytr, yte = tr.popularity.values, te.popularity.values
    A = Pipeline([('pre', pre()), ('m', HistGradientBoostingRegressor(
        random_state=SEED, early_stopping=False, **hp))]).fit(tr, ytr)
    nz = tr[ytr > 0]
    B = Pipeline([('pre', pre()), ('m', HistGradientBoostingRegressor(
        random_state=SEED, early_stopping=False, **hp))]).fit(nz, nz.popularity.values)
    clf = Pipeline([('pre', pre()), ('m', HistGradientBoostingClassifier(
        random_state=SEED, early_stopping=False,
        learning_rate=hp['learning_rate'], max_leaf_nodes=hp['max_leaf_nodes'],
        min_samples_leaf=hp['min_samples_leaf'],
        l2_regularization=hp['l2_regularization'], max_iter=hp['max_iter']))]
        ).fit(tr, (ytr > 0).astype(int))
    pA = A.predict(te); pC = clf.predict_proba(te)[:, 1] * B.predict(te)
    mA, mC = core.metrics(yte, pA), core.metrics(yte, pC)
    rows.append(dict(rep=rep, direct_R2=mA['R2'], hurdle_R2=mC['R2'],
                     d_R2=mC['R2']-mA['R2'], direct_RMSE=mA['RMSE'],
                     hurdle_RMSE=mC['RMSE'], d_RMSE=mC['RMSE']-mA['RMSE'],
                     direct_MAE=mA['MAE'], hurdle_MAE=mC['MAE'],
                     d_MAE=mC['MAE']-mA['MAE']))
    print(f"  rep{rep} dR2={rows[-1]['d_R2']:+.4f} dRMSE={rows[-1]['d_RMSE']:+.4f} "
          f"dMAE={rows[-1]['d_MAE']:+.4f}", flush=True)
r = pd.DataFrame(rows); r.to_csv('exp4_hurdle_repeats.csv', index=False)
print('\nhurdle minus direct, across 5 grouped splits:')
for c in ['d_R2', 'd_RMSE', 'd_MAE']:
    print(f'  {c:8s} mean {r[c].mean():+.4f}  sd {r[c].std():.4f}  '
          f'wins {int((r[c] < 0).sum() if "R2" not in c else (r[c] > 0).sum())}/5')
