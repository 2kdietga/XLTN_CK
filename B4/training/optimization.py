"""Grid search for B4 HMM state and mixture counts."""

from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .cross_validation import evaluate_cv, folds_for


def rank(rows):
    return rows.sort_values(
        ['mean_accuracy', 'std_accuracy', 'n_states', 'n_mixes'],
        ascending=[False, True, True, True], na_position='last').reset_index(drop=True)


def grid_search(df, base, states=(3, 4, 5), mixes=(1, 2, 3),
                topologies=('bakis_tempered',), covariances=('diag',),
                n_splits=5, output=None):
    """Search configurations with identical speaker-exclusive CV folds."""
    folds = folds_for(df, n_splits=n_splits)
    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    combinations = list(product(states, mixes, topologies, covariances))
    rows = []
    best_accuracy = -np.inf
    for n_states, n_mixes, topology, covariance in tqdm(
            combinations, desc='B4 grid search', unit='config'):
        is_bakis = topology == 'bakis_tempered'
        config = replace(
            base, n_states=int(n_states), n_mixes=int(n_mixes),
            topology='left-right' if is_bakis else topology,
            ablation_mode='bakis_tempered' if is_bakis else 'none',
            covariance_type=covariance)
        row = asdict(config)
        row['searched_topology'] = topology
        try:
            result = evaluate_cv(df, config, folds=folds, feature_cache=cache, predictions=True)
            predictions = result.pop('predictions')
            if output is not None and result['mean_accuracy'] > best_accuracy:
                best_accuracy = result['mean_accuracy']
                predictions.to_csv(Path(output).parent / 'best_oof_predictions.csv', index=False)
            row.update(result)
            row.update(status='ok', error='')
            tqdm.write(f'{n_states} states / {n_mixes} mixes / {topology}: '
                       f'{result["mean_accuracy"]:.2%} ± {result["std_accuracy"]:.2%}')
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            row.update(mean_accuracy=np.nan, std_accuracy=np.nan,
                       fold_scores=[], status='failed',
                       error=f'{type(exc).__name__}: {exc}')
            tqdm.write(f'{n_states} states / {n_mixes} mixes / {topology}: '
                       f'failed ({type(exc).__name__}: {exc})')
        rows.append(row)
        if output is not None:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(output, index=False)

    results = pd.DataFrame(rows)
    results.to_csv(output, index=False) if output is not None else None
    if output is not None:
        from ..visualization import plot_grid
        plot_grid(results, Path(output).parent)
        best_path = Path(output).parent / 'best_oof_predictions.csv'
        if best_path.exists():
            from ..evaluation import _write_confusion, _metrics, save_json
            best_predictions = pd.read_csv(best_path)
            _write_confusion(best_predictions, sorted(df.label.unique()), Path(output).parent, prefix='cv_')
            save_json(Path(output).parent / 'cv_metrics.json', _metrics(best_predictions, n_splits))
    successful = results[results.status == 'ok']
    return rank(successful) if not successful.empty else successful
