from dataclasses import replace, asdict
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from .cross_validation import evaluate_cv, folds_for

def rank(rows):
    return rows.sort_values(['mean_accuracy', 'std_accuracy', 'n_features', 'n_states', 'n_mixes'],
                            ascending=[False, True, True, True, True]).reset_index(drop=True)

def grid_search(df, base, output, folds=None):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    folds = folds if folds is not None else folds_for(df)
    rows = []
    feature_cache = {}
    combinations = product((13, 26, 39), (3, 4, 5), (1, 2, 3))
    for n_features, n_states, n_mixes in tqdm(combinations, total=27, desc='Grid search', unit='config'):
        config = replace(base, n_features=n_features, n_states=n_states, n_mixes=n_mixes)
        start = perf_counter()
        row = asdict(config)
        try:
            row.update(evaluate_cv(df, config, folds=folds, feature_cache=feature_cache))
            row['status'], row['error'] = 'ok', ''
        except Exception as exc:
            row.update(mean_accuracy=float('nan'), std_accuracy=float('nan'), fold_scores=[],
                       status='failed', error=f'{type(exc).__name__}: {exc}')
        row['elapsed_seconds'] = perf_counter() - start
        rows.append(row)
        accuracy = f'{row["mean_accuracy"]:.2%}' if row['status'] == 'ok' else row['error']
        tqdm.write(f'{n_features}/{n_states}/{n_mixes}: {row["status"]} | accuracy: {accuracy}')
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    return rank(result[result.status == 'ok'])

def optuna_search(df, base, trials, storage=None, study_name='b3-mfcc', folds=None,
                  feature_cache=None, on_trial=None, patience=0):
    import optuna
    from optuna.samplers import TPESampler
    folds = folds if folds is not None else folds_for(df)
    if feature_cache is None:
        feature_cache = {}
    def objective(trial):
        covariance_type = (trial.suggest_categorical('covariance_type', ['diag', 'tied'])
                           if base.tune_covariance else base.covariance_type)
        params = dict(frame_ms=trial.suggest_categorical('frame_ms', [20., 25., 30.]),
                      hop_ms=trial.suggest_categorical('hop_ms', [5., 10., 15.]),
                      n_fft=trial.suggest_categorical('n_fft', [512, 1024]),
                      n_mels=trial.suggest_categorical('n_mels', [26, 40, 64]),
                      min_covar=trial.suggest_float('min_covar',
                                                    1e-3 if covariance_type == 'full' else 1e-5,
                                                    1e-2, log=True))
        if base.ablation_mode == 'bakis_tempered':
            params['alpha'] = trial.suggest_float('alpha', 1.0 / base.n_features, 1.0)
            params['skip_ratio'] = trial.suggest_float('skip_ratio', 0.0, 0.3)
            params['pre_emphasis'] = trial.suggest_categorical('pre_emphasis', [0.0, 0.97])
        else:
            params['use_scaler'] = trial.suggest_categorical('use_scaler', [False, True])
            params['drop_c0'] = trial.suggest_categorical('drop_c0', [False, True])
            params['pre_emphasis'] = trial.suggest_categorical('pre_emphasis', [0.0, 0.97])
            if base.n_features > 13:
                params['delta_width'] = trial.suggest_categorical('delta_width', [5, 7, 9])
        params['covariance_type'] = covariance_type
        config = replace(base, **params)
        try:
            result = evaluate_cv(df, config, folds=folds, feature_cache=feature_cache)
        except np.linalg.LinAlgError as exc:
            trial.set_user_attr('error', f'{type(exc).__name__}: {exc}')
            raise optuna.TrialPruned(f'Degenerate covariance: {exc}') from exc
        except ValueError as exc:
            trial.set_user_attr('error', f'{type(exc).__name__}: {exc}')
            raise optuna.TrialPruned(f'HMM evaluation failed: {exc}') from exc
        trial.set_user_attr('std_accuracy', result['std_accuracy'])
        trial.set_user_attr('fold_scores', result['fold_scores'])
        return result['mean_accuracy']
    study = optuna.create_study(direction='maximize', sampler=TPESampler(
                                seed=base.random_state, multivariate=True, n_startup_trials=6),
                                study_name=study_name)
    # Evaluate the known grid configuration first; optimization cannot silently
    # discard it by only trying random preprocessing combinations.
    initial = {key: getattr(base, key) for key in
               ('frame_ms', 'hop_ms', 'n_fft', 'n_mels', 'min_covar',
                'use_scaler', 'drop_c0', 'pre_emphasis')}
    if base.ablation_mode == 'bakis_tempered':
        initial.update(alpha=base.alpha, skip_ratio=base.skip_ratio,
                       pre_emphasis=base.pre_emphasis)
        initial.pop('use_scaler')
        initial.pop('drop_c0')
    elif base.n_features > 13:
        initial['delta_width'] = base.delta_width
    if base.tune_covariance:
        initial['covariance_type'] = base.covariance_type if base.covariance_type in ('diag', 'tied') else 'diag'
    study.enqueue_trial(initial)
    if base.tune_covariance and trials > 1:
        study.enqueue_trial({**initial, 'covariance_type': 'tied' if initial['covariance_type'] == 'diag' else 'diag'})
    with tqdm(total=trials, desc=f'Optuna {study_name}', unit='trial') as progress:
        best_key = None
        stale = 0
        def update_progress(study, trial):
            nonlocal best_key, stale
            progress.update(1)
            key = ((trial.value, -trial.user_attrs.get('std_accuracy', float('inf')))
                   if trial.state == optuna.trial.TrialState.COMPLETE else None)
            if key is not None and (best_key is None or key > best_key):
                best_key, stale = key, 0
            else:
                stale += 1
            if on_trial is not None:
                on_trial(study)
            if study.best_trials:
                progress.set_postfix(accuracy=f'{trial.value:.2%}' if trial.value is not None else 'failed',
                                     best=f'{study.best_value:.2%}',
                                     seconds=round(trial.duration.total_seconds(), 1))
            else:
                progress.set_postfix(accuracy='failed')
            if patience > 0 and trial.number + 1 >= 15 and stale >= patience:
                tqdm.write(f'{study_name}: stopped after {stale} trials without improvement')
                study.stop()
        study.optimize(objective, n_trials=trials, catch=(ValueError, RuntimeError),
                       callbacks=[update_progress], show_progress_bar=False)
    return study

def optimize_top_k(df, top, base, trials, output, folds, patience=0):
    import optuna
    trial_rows, ranking = [], []
    feature_cache = {}
    def trial_records(study, fixed):
        return [{'study': study.study_name, 'number': trial.number,
                 'state': trial.state.name, 'value': trial.value,
                 **asdict(fixed), **trial.params,
                 'elapsed_seconds': trial.duration.total_seconds() if trial.duration is not None else None,
                 'std_accuracy': trial.user_attrs.get('std_accuracy'),
                 'error': trial.user_attrs.get('error'),
                 'fold_scores': json.dumps(trial.user_attrs.get('fold_scores', []))}
                for trial in study.trials]
    for index, row in top.iterrows():
        fixed = replace(base, n_features=int(row.n_features), n_states=int(row.n_states),
                        n_mixes=int(row.n_mixes))
        def save_trials(study):
            pd.DataFrame(trial_rows + trial_records(study, fixed)).to_csv(
                Path(output) / 'optuna_trials.csv', index=False)
        study = optuna_search(df, fixed, trials, study_name=f'top_{index + 1}', folds=folds,
                              feature_cache=feature_cache, on_trial=save_trials, patience=patience)
        trial_rows.extend(trial_records(study, fixed))
        complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if complete:
            best = min(complete, key=lambda t: (-t.value, t.user_attrs['std_accuracy'], t.number))
            config = replace(fixed, **best.params)
            ranking.append({**asdict(config), 'mean_accuracy': best.value,
                            'std_accuracy': best.user_attrs['std_accuracy'],
                            'fold_scores': best.user_attrs['fold_scores'], 'study': study.study_name,
                            'trial_number': best.number})
    if not ranking:
        raise RuntimeError('No successful Optuna trials')
    ranked = rank(pd.DataFrame(ranking))
    ranked.to_csv(Path(output) / 'optuna_ranking.csv', index=False)
    selected = {key: ranked.iloc[0][key] for key in asdict(base)}
    selected = {key: value.item() if hasattr(value, 'item') else value for key, value in selected.items()}
    (Path(output) / 'best_config.json').write_text(json.dumps(selected, indent=2), encoding='utf-8')
    return replace(base, **selected)
