"""Experiment 2 — zero-popularity treatment: direct regression vs a hurdle model.

14.1% of tracks sit at popularity exactly 0, and they cluster hard by genre
(68% of jazz, 66% of Iranian). Milestone 2 asserted these were missing play
data; that is not established by the documentation, so this experiment tests
the competing structural hypotheses instead of assuming one.

  A. Direct     - one regressor on the full population.
  B. Drop-zeros - regressor trained on y>0 only, still SCORED on the full test
                  population (the Milestone 2 feedback's point: a model trained
                  without zeros is not comparable unless the test set matches).
  C. Hurdle     - P(y>0) classifier x E[y | y>0] regressor, both trained on
                  train, multiplied at predict time.

All three are scored on the identical untouched test set. A conditional
evaluation restricted to y>0 is reported separately and labelled as such.
"""
import json, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import core

SEED = core.SEED


def pre():
    return ColumnTransformer([
        ('aud', StandardScaler(), core.AUDIO),
        ('gen', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['track_genre']),
        ('art', Pipeline([('te', core.ArtistTargetEncoder(m=10.0)),
                          ('sc', StandardScaler())]), ['artists','track_id','song_id']),
    ])


def main():
    hp = json.load(open('best_params.json'))['HistGB']
    print('using tuned HistGB params:', hp, flush=True)

    d = core.load()
    tr, te = core.holdout(d)
    ytr, yte = tr.popularity.values, te.popularity.values
    print(f'train {len(tr)} ({(ytr==0).mean():.1%} zero) | '
          f'test {len(te)} ({(yte==0).mean():.1%} zero)', flush=True)

    rows = []

    # ---- A. direct regression on the full population ----------------------
    A = Pipeline([('pre', pre()),
                  ('m', HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, **hp))]).fit(tr, ytr)
    pA = A.predict(te)
    rows.append(dict(model='A. Direct regression', **core.metrics(yte, pA)))

    # ---- B. trained without zeros, scored on the full population ----------
    nz = tr[ytr > 0]
    B = Pipeline([('pre', pre()),
                  ('m', HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, **hp))]
                 ).fit(nz, nz.popularity.values)
    pB = B.predict(te)
    rows.append(dict(model='B. Drop-zeros (scored on full test)',
                     **core.metrics(yte, pB)))

    # ---- C. hurdle --------------------------------------------------------
    clf = Pipeline([('pre', pre()),
                    ('m', HistGradientBoostingClassifier(random_state=SEED, early_stopping=False,
                          learning_rate=hp.get('learning_rate', 0.1),
                          max_leaf_nodes=hp.get('max_leaf_nodes', 31),
                          min_samples_leaf=hp.get('min_samples_leaf', 20),
                          l2_regularization=hp.get('l2_regularization', 0.0),
                          max_iter=hp.get('max_iter', 200)))]
                   ).fit(tr, (ytr > 0).astype(int))
    p_pos = clf.predict_proba(te)[:, 1]
    pC = p_pos * B.predict(te)                      # E[y] = P(y>0) * E[y|y>0]
    rows.append(dict(model='C. Hurdle (classifier x conditional)',
                     **core.metrics(yte, pC)))

    gate = dict(
        roc_auc=float(roc_auc_score((yte > 0).astype(int), p_pos)),
        avg_precision=float(average_precision_score((yte > 0).astype(int), p_pos)),
        brier=float(brier_score_loss((yte > 0).astype(int), p_pos)),
        accuracy=float(((p_pos > .5).astype(int) == (yte > 0).astype(int)).mean()))
    print('\nhurdle gate (is popularity > 0?):', {k: round(v, 4) for k, v in gate.items()},
          flush=True)

    print('\nFULL test population (n=%d):' % len(yte), flush=True)
    full = pd.DataFrame(rows)
    print(full.to_string(index=False, float_format=lambda v: f'{v:.4f}'), flush=True)

    # ---- conditional evaluation, labelled separately ----------------------
    msk = yte > 0
    cond = pd.DataFrame([
        dict(model='A. Direct regression', **core.metrics(yte[msk], pA[msk])),
        dict(model='B. Drop-zeros', **core.metrics(yte[msk], pB[msk])),
        dict(model='C. Hurdle', **core.metrics(yte[msk], pC[msk])),
    ])
    print('\nCONDITIONAL on y>0 only (n=%d) - NOT comparable to the table above:'
          % msk.sum(), flush=True)
    print(cond.to_string(index=False, float_format=lambda v: f'{v:.4f}'), flush=True)

    full.to_csv('exp2_hurdle_full.csv', index=False)
    cond.to_csv('exp2_hurdle_conditional.csv', index=False)
    json.dump(gate, open('exp2_gate.json', 'w'), indent=2)
    print('\nwrote exp2_hurdle_full.csv, exp2_hurdle_conditional.csv, exp2_gate.json',
          flush=True)


if __name__ == '__main__':
    main()
