from dataclasses import replace, asdict
from itertools import product
from pathlib import Path
from time import perf_counter
import json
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
    combinations = product((13, 26, 39), (3, 4, 5), (1, 2, 3))
    for n_features, n_states, n_mixes in tqdm(combinations, total=27, desc='Grid search', unit='config'):
        config = replace(base, n_features=n_features, n_states=n_states, n_mixes=n_mixes)
        start = perf_counter()
        row = asdict(config)
        try:
            row.update(evaluate_cv(df, config, folds=folds))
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

def optuna_search(df, base, trials, storage=None, study_name='b3-mfcc', folds=None):
    import optuna
    from optuna.samplers import TPESampler
    folds = folds if folds is not None else folds_for(df)
    def objective(trial):
        params = dict(frame_ms=trial.suggest_categorical('frame_ms', [20., 25., 30.]),
                      hop_ms=trial.suggest_categorical('hop_ms', [5., 10., 15.]),
                      n_fft=trial.suggest_categorical('n_fft', [512, 1024]),
                      n_mels=trial.suggest_categorical('n_mels', [26, 40, 64]),
                      min_covar=trial.suggest_float('min_covar', 1e-5, 1e-2, log=True),
                      tol=trial.suggest_float('tol', 1e-4, 1e-2, log=True),
                      n_iter=trial.suggest_int('n_iter', 50, 200))
        if base.n_features > 13:
            params['delta_width'] = trial.suggest_categorical('delta_width', [5, 7, 9])
        config = replace(base, **params)
        result = evaluate_cv(df, config, folds=folds)
        trial.set_user_attr('std_accuracy', result['std_accuracy'])
        trial.set_user_attr('fold_scores', result['fold_scores'])
        return result['mean_accuracy']
    study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=base.random_state),
                                study_name=study_name)
    with tqdm(total=trials, desc=f'Optuna {study_name}', unit='trial') as progress:
        def update_progress(study, trial):
            progress.update(1)
            if study.best_trials:
                progress.set_postfix(accuracy=f'{trial.value:.2%}' if trial.value is not None else 'failed',
                                     best=f'{study.best_value:.2%}')
            else:
                progress.set_postfix(accuracy='failed')
        study.optimize(objective, n_trials=trials, catch=(ValueError, RuntimeError),
                       callbacks=[update_progress], show_progress_bar=False)
    return study

def optimize_top_k(df, top, base, trials, output, folds):
    import optuna
    trial_rows, ranking = [], []
    for index, row in top.iterrows():
        fixed = replace(base, n_features=int(row.n_features), n_states=int(row.n_states),
                        n_mixes=int(row.n_mixes))
        study = optuna_search(df, fixed, trials, study_name=f'top_{index + 1}', folds=folds)
        for trial in study.trials:
            trial_rows.append({'study': study.study_name, 'number': trial.number,
                               'state': trial.state.name, 'value': trial.value,
                               **asdict(fixed), **trial.params,
                               'std_accuracy': trial.user_attrs.get('std_accuracy'),
                               'fold_scores': json.dumps(trial.user_attrs.get('fold_scores', []))})
        pd.DataFrame(trial_rows).to_csv(Path(output) / 'optuna_trials.csv', index=False)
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
