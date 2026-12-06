"""Experiment 5 - checks promised in Milestone 2 and a fair comparison with Kaggle.

  5a. Rerun the Kaggle notebooks' own tasks, as written, then under a split by song:
      - Genre Predictor (decision tree, 114 genres) with and without the row index.
      - Song Popularity Prediction (popular = popularity > 50, random forest),
        precision and recall for the POPULAR class.
      - ANN classifier (hit = popularity above the median, audio only), test set scored.
  5b. A feed forward network (MLP) next to the tree models on the main regression task.
  5c. SHAP values for the main HistGB model, summed by feature group.

Everything uses the same song grouped split as Experiments 0 to 4.
"""
import json, sys, time, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split, GroupShuffleSplit, GroupKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import core

SEED = core.SEED
OUT = {}


def song_split(d, test_size, seed=SEED):
    i_tr, i_te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed)
                      .split(d, groups=d.song_id))
    return d.iloc[i_tr].reset_index(drop=True), d.iloc[i_te].reset_index(drop=True)


def row_split(d, test_size, seed=SEED):
    tr, te = train_test_split(d, test_size=test_size, random_state=seed)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def clf_scores(y, p):
    return dict(accuracy=accuracy_score(y, p), precision_pos=precision_score(y, p),
                recall_pos=recall_score(y, p), f1_pos=f1_score(y, p))


def kaggle_genre(raw):
    """Genre Predictor: decision tree on every numeric column, 50/50 split."""
    res = {}
    base = raw.dropna().drop_duplicates()
    X_all = base.drop(columns=['track_id', 'artists', 'album_name', 'track_name', 'track_genre'])
    y = base['track_genre']
    for name, X in [('as_published_with_row_index', X_all),
                    ('row_index_removed', X_all.drop(columns=['Unnamed: 0']))]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=SEED)
        m = DecisionTreeClassifier(random_state=SEED).fit(Xtr, ytr)
        res[name] = float(accuracy_score(yte, m.predict(Xte)))
    res['rows_removed_by_drop_duplicates'] = int(len(raw.dropna()) - len(base))
    return res


def kaggle_popular(d):
    """Song Popularity Prediction: popular = popularity > 50, one hot genre, random forest."""
    res = {}
    feats = core.AUDIO + ['track_genre']
    pre = ColumnTransformer([('num', 'passthrough', core.AUDIO),
                             ('gen', OneHotEncoder(handle_unknown='ignore'), ['track_genre'])])
    for split_name, splitter in [('row_split_85_15', row_split), ('song_split_85_15', song_split)]:
        tr, te = splitter(d, 0.15)
        ytr, yte = (tr.popularity > 50).astype(int), (te.popularity > 50).astype(int)
        m = Pipeline([('pre', pre), ('rf', RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=SEED))]).fit(tr[feats], ytr)
        p = m.predict(te[feats])
        res[split_name] = clf_scores(yte, p)
        # the notebook's own formula, which uses the NEGATIVE class cell
        tn = int(((p == 0) & (yte == 0)).sum()); fn = int(((p == 0) & (yte == 1)).sum())
        fp = int(((p == 1) & (yte == 0)).sum())
        # conf_matrix[0,0]/(conf_matrix[0,0]+conf_matrix[0,1]) and [0,0]/([0,0]+[1,0])
        res[split_name]['notebook_formula_precision'] = tn / (tn + fp)
        res[split_name]['notebook_formula_recall'] = tn / (tn + fn)
        res[split_name]['positive_rate'] = float(yte.mean())
    return res


def kaggle_ann(d):
    """ANN classifier: hit = popularity above the median, audio features only, test set scored."""
    res = {}
    med = d.popularity.median()
    for split_name, splitter in [('row_split', row_split), ('song_split', song_split)]:
        tr, te = splitter(d, 0.15)
        ytr, yte = (tr.popularity > med).astype(int), (te.popularity > med).astype(int)
        m = Pipeline([('sc', StandardScaler()),
                      ('mlp', MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=40,
                                            early_stopping=False, random_state=SEED))]
                     ).fit(tr[core.AUDIO], ytr)
        res[split_name] = clf_scores(yte, m.predict(te[core.AUDIO]))
    res['median_threshold'] = float(med)
    return res


def main_pre():
    return ColumnTransformer([
        ('aud', StandardScaler(), core.AUDIO),
        ('gen', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['track_genre']),
        ('art', Pipeline([('te', core.ArtistTargetEncoder(m=10.0)),
                          ('sc', StandardScaler())]), ['artists', 'track_id', 'song_id'])])


def mlp_regression(d):
    """Feed forward network on the main task, tuned with GroupKFold by song inside training."""
    tr, te = core.holdout(d)
    grid = [dict(hidden_layer_sizes=(64,), alpha=1e-3),
            dict(hidden_layer_sizes=(128, 64), alpha=1e-3),
            dict(hidden_layer_sizes=(128, 64), alpha=1e-2)]

    def make(cfg):
        return Pipeline([('pre', main_pre()), ('m', TransformedTargetRegressor(
            regressor=MLPRegressor(max_iter=60, early_stopping=False, random_state=SEED,
                                   learning_rate_init=1e-3, batch_size=256, **cfg),
            transformer=StandardScaler()))])
    cv = []
    for cfg in grid:
        rm = []
        for i_fit, i_val in GroupKFold(3).split(tr, groups=tr.song_id):
            a, b = tr.iloc[i_fit], tr.iloc[i_val]
            p = make(cfg).fit(a, a.popularity.values).predict(b)
            rm.append(core.metrics(b.popularity.values, p)['RMSE'])
        cv.append(float(np.mean(rm)))
        print('  mlp', cfg, 'cv_rmse %.3f' % cv[-1], flush=True)
    best = grid[int(np.argmin(cv))]
    m = make(best).fit(tr, tr.popularity.values)
    return dict(grid=[str(g) for g in grid], cv_rmse=cv, best=str(best),
                test=core.metrics(te.popularity.values, m.predict(te)))


def shap_groups(d):
    import shap
    hp = json.load(open('best_params.json'))['HistGB']
    tr, te = core.holdout(d)
    pre = main_pre()
    Xtr = pre.fit_transform(tr, tr.popularity.values)
    Xte = pre.transform(te)
    names = pre.get_feature_names_out()
    m = HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, **hp).fit(Xtr, tr.popularity.values)
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(Xte), 3000, replace=False)
    sv = shap.TreeExplainer(m).shap_values(Xte[idx])
    grp = np.array(['audio' if n.startswith('aud__') else 'genre' if n.startswith('gen__') else 'artist'
                    for n in names])
    # per row, add the SHAP values inside each group, then average the absolute group total
    out = {g: float(np.abs(sv[:, grp == g].sum(1)).mean()) for g in ['audio', 'genre', 'artist']}
    tot = sum(out.values())
    return dict(mean_abs_shap=out, share={g: v / tot for g, v in out.items()}, rows=3000)


def main():
    raw = pd.read_csv(core._find_csv())
    d = core.load()
    for name, fn, arg in [('kaggle_genre', kaggle_genre, raw), ('kaggle_popular', kaggle_popular, d),
                          ('kaggle_ann', kaggle_ann, d), ('mlp_regression', mlp_regression, d),
                          ('shap_groups', shap_groups, d)]:
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        t = time.time()
        OUT[name] = fn(arg)
        print(name, json.dumps(OUT[name], default=float)[:600], '(%.0fs)' % (time.time() - t), flush=True)
        json.dump(OUT, open('exp5_extras.json', 'w'), indent=2, default=float)


if __name__ == '__main__':
    main()
