#!/usr/bin/env python3
"""Per-analysis cohort comparisons with explicit routes, corrections and endpoints."""
from pathlib import Path
import argparse
import html
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.core import ROOT, config, require_slurm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skcm-publication', type=Path)
    args = p.parse_args()
    require_slurm()
    if args.skcm_publication is not None:
        from common.skcm_design import DESIGN, COX_MODEL_TO_COMPARISON
        if config().get('design') != DESIGN:
            p.error('--skcm-publication requires the expanded SKCM design')
        root = args.skcm_publication.resolve()
        root.relative_to(ROOT)
        tasks = ['tcga']
        metrics = pd.read_csv(root / 'tcga/results/metrics.csv', float_precision='round_trip')
        metrics['model'] = metrics.model.replace(COX_MODEL_TO_COMPARISON)
    else:
        root, tasks = ROOT, config()['tasks']
        metrics = pd.read_csv(ROOT / 'reports/metrics.csv')
    render(metrics, root, tasks, publication=args.skcm_publication is not None)


def render(metrics, root, tasks, *, publication=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    gallery = ['<!doctype html><meta charset="utf-8"><title>M1000 survival complete</title>',
        '<h1>M1000 survival benchmark</h1><p>Frozen encoders; held-out survival evaluation. Transductive input routes and corrections are labelled explicitly.</p>']
    means = []
    for task in tasks:
        task_metrics = metrics[metrics.task.eq(task)]
        gallery.append('<h2>' + html.escape(task) + '</h2>')
        for correction in sorted(task_metrics.correction.unique()):
            for route in sorted(set(task_metrics.loc[task_metrics.family.eq('m1000'), 'route'])):
                selected = task_metrics[task_metrics.correction.eq(correction) &
                    (task_metrics.route.eq(route) | ~task_metrics.family.eq('m1000'))].copy()
                applicable = set(selected.loc[selected.family.eq('m1000'), 'cohort'])
                selected = selected[selected.cohort.isin(applicable)]
                if selected.empty:
                    continue
                for metric, ylabel in [('cindex', 'Harrell C-index'), ('estimate', 'Time-dependent AUC')]:
                    pivot = selected.pivot(index='cohort', columns='model', values=metric).sort_index()
                    # Every compared method must have a finite estimate for a
                    # cohort to contribute to that panel's equal-cohort summary.
                    matched = pivot[np.isfinite(pivot).all(axis=1)]
                    for model in pivot.columns:
                        means.append({'task': task, 'correction': correction, 'm1000_route': route,
                            'model': model, 'metric': metric, 'equal_cohort_mean': matched[model].mean(),
                            'jointly_evaluable_cohorts': len(matched), 'total_cohorts': len(pivot)})
                    figure, ax = plt.subplots(figsize=(max(9, .42 * len(pivot)), 5))
                    positions = np.arange(len(pivot))
                    offsets = np.linspace(-.28, .28, max(1, len(pivot.columns)))
                    for offset, model in zip(offsets, pivot.columns):
                        ax.plot(positions + offset, pivot[model], 'o', ms=4, label=model)
                    ax.axhline(.5, color='grey', lw=.8, ls='--')
                    ax.set_xticks(positions, pivot.index, rotation=55, ha='right')
                    ax.set_ylabel(ylabel)
                    ax.set_title(f'{task} · {route} · {correction}')
                    ax.set_ylim(0, 1)
                    ax.legend(fontsize=6, loc='upper left', bbox_to_anchor=(1, 1))
                    caption = 'Native endpoints retained. TD-AUC horizons use held-out outcomes and are descriptive. Baselines retain their labelled native source preprocessing.'
                    figure.text(.01, .01, caption, fontsize=6)
                    figure.tight_layout(rect=(0, .04, 1, 1))
                    stem = root / task / 'plots' / f'{metric}_{route}_{correction}'
                    for extension in ('png', 'pdf', 'svg'):
                        figure.savefig(stem.with_suffix('.' + extension), dpi=220, bbox_inches='tight')
                    plt.close(figure)
                    selected.to_csv(stem.with_suffix('.csv'), index=False)
                    relative = stem.relative_to(root)
                    gallery.append(f'<p>{html.escape(str(relative))}</p><a href="{relative}.pdf"><img src="{relative}.png" style="max-width:100%"></a>')
    if publication:
        pd.DataFrame(means).to_csv(root / 'tcga/results/equal_cohort_means.csv', index=False)
    else:
        pd.DataFrame(means).to_csv(root / 'reports/equal_cohort_means.csv', index=False)
        (root / 'index.html').write_text('\n'.join(gallery), encoding='utf-8')


if __name__ == '__main__':
    main()
