from dataclasses import replace

import numpy as np
import pandas as pd
from tqdm import tqdm

from B3.training import cross_validation
from B3.training.cross_validation import folds_for


def grid_search(train, base_config, states, mixes, folds=5, out_csv=None,
                topologies=('left-right',), covariances=('diag',)):
    split_indices = folds_for(train, n_splits=folds)
    feature_cache = {}
    rows = []
    combos = [(int(s), int(m), t, c) for s in states for m in mixes
              for t in topologies for c in covariances]
    for n_states, n_mixes, topology, covariance in tqdm(combos, desc='B4 Grid search', unit='config'):
        ablation = 'bakis_tempered' if topology == 'bakis_tempered' else 'none'
        config = replace(base_config, n_states=n_states, n_mixes=n_mixes,
                         topology='left-right' if ablation != 'none' else topology,
                         ablation_mode=ablation, covariance_type=covariance)
        row = {'n_features': 39, 'n_fft': 512, 'frame_ms': 25.0, 'hop_ms': 10.0,
               'n_states': n_states, 'n_mixes': n_mixes,
               'topology': topology, 'covariance_type': covariance, 'status': 'ok'}
        try:
            if ablation == 'bakis_tempered':
                from B3.models.ablation_bakis_hmm import activate
                activate()
            else:
                from B3.models.gmm_hmm import VowelHMM
                cross_validation.VowelHMM = VowelHMM
            result = cross_validation.evaluate_cv(train, config.to_b3(), folds=split_indices,
                                 feature_cache=feature_cache)
            row.update(mean_accuracy=result['mean_accuracy'], std_accuracy=result['std_accuracy'],
                       fold_scores=str([round(x, 6) for x in result['fold_scores']]))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            row.update(mean_accuracy=np.nan, std_accuracy=np.nan,
                       fold_scores='', status=f'failed: {type(exc).__name__}: {exc}')
        rows.append(row)
        if out_csv:
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        score = row.get('mean_accuracy', np.nan)
        tqdm.write(f'{n_states} states / {n_mixes} mixes: {row["status"]} | CV={score:.4f}'
                   if np.isfinite(score) else f'{n_states} states / {n_mixes} mixes: {row["status"]}')
    results = pd.DataFrame(rows).sort_values(
        ['mean_accuracy', 'std_accuracy', 'n_states', 'n_mixes'],
        ascending=[False, True, True, True], na_position='last').reset_index(drop=True)
    if out_csv:
        results.to_csv(out_csv, index=False)
    return results
