"""Figures for the Milestone 4 report."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, json

INK = '#1a1a1a'; MUTED = '#6b6b6b'; GRID = '#e3e3e3'
BLUE = '#3b6ea5'; WARM = '#b5651d'; PALE = '#b9c6d6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False})


def fig_splitgap():
    g = json.load(open('exp0_splitgap.json'))
    labels = ['Split by row\n(Kaggle)', 'Split by\ntrack ID', 'Split by song\n(no leak)']
    vals = [g['naive_all']['R2'], g['grouped_by_track_id']['R2'], g['grouped']['R2']]
    cols = [WARM, PALE, BLUE]
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    b = ax.bar(labels, vals, color=cols, width=.58)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + .012, f'{v:.3f}',
                ha='center', fontsize=8.5, color=INK)
    ax.set_ylabel('Test $R^2$'); ax.set_ylim(0, .72)
    ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_title('The same model scored under three splitting rules',
                 fontsize=9.5, loc='left', pad=9)
    fig.tight_layout(); fig.savefig('fig1_splitgap.png', dpi=300)


def fig_groups():
    d = pd.read_csv('exp1_featuregroups.csv')
    d = d[d.model != 'Mean baseline']
    order = ['audio', 'genre', 'artist', 'audio+genre',
             'audio+artist', 'genre+artist', 'audio+genre+artist']
    pretty = ['audio', 'genre', 'artist', 'audio\n+genre',
              'audio\n+artist', 'genre\n+artist', 'all\nthree']
    models = ['Ridge', 'RandomForest', 'HistGB']
    cols = {'Ridge': PALE, 'RandomForest': BLUE, 'HistGB': WARM}
    x = np.arange(len(order)); w = .26
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    for i, m in enumerate(models):
        s = d[d.model == m].set_index('features').loc[order, 'R2'].values
        ax.bar(x + (i - 1) * w, s, w, label=m, color=cols[m])
    ax.set_xticks(x); ax.set_xticklabels(pretty)
    ax.set_ylabel('Test $R^2$'); ax.set_ylim(0, .60)
    ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc='upper left', fontsize=8.5)
    ax.set_title('Every subset of {audio, genre, artist}, split by song',
                 fontsize=9.5, loc='left', pad=9)
    fig.tight_layout(); fig.savefig('fig2_featuregroups.png', dpi=300)


def fig_hurdle():
    try:
        f = pd.read_csv('exp2_hurdle_full.csv')
    except FileNotFoundError:
        return
    lab = ['Direct', 'Drop zeros', 'Hurdle']
    x = np.arange(3); w = .36
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    for i, (m, c) in enumerate([('RMSE', PALE), ('MAE', BLUE)]):
        b = ax.bar(x + (i - .5) * w, f[m], w, color=c, label=m)
        for r, v in zip(b, f[m]):
            ax.text(r.get_x() + r.get_width() / 2, v + .15, f'{v:.2f}',
                    ha='center', fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylabel('Test error, all songs (lower is better)')
    ax.set_ylim(0, f.RMSE.max() * 1.22)
    ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc='upper left', fontsize=8.5)
    ax.set_title('Three ways to handle zeros, scored on the same test songs',
                 fontsize=9.5, loc='left', pad=9)
    fig.tight_layout(); fig.savefig('fig4_hurdle.png', dpi=300)


def fig_perm():
    try:
        s = pd.read_csv('exp3_permimp_summary.csv', index_col=0)
    except FileNotFoundError:
        return
    s = s.sort_values('mean')
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    ax.barh(s.index, s['mean'], color=BLUE, height=.55)
    for i, (n, v) in enumerate(s['mean'].items()):
        ax.text(v + .18, i, f'{v:.2f}', va='center', fontsize=8.5, color=INK)
    ax.set_xlim(0, s['mean'].max() * 1.16)
    ax.set_xlabel('Increase in RMSE when the block is permuted')
    ax.xaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_title('Grouped permutation importance', fontsize=9.5, loc='left', pad=9)
    fig.tight_layout(); fig.savefig('fig3_permimp.png', dpi=300)


if __name__ == '__main__':
    fig_splitgap(); fig_groups(); fig_hurdle(); fig_perm()
    print('figures written')
