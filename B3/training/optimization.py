from dataclasses import replace, asdict
from itertools import product
from pathlib import Path
import pandas as pd
from .cross_validation import evaluate_cv


def grid_search(df, base, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for n_features, n_states, n_mixes in product((13,26,39),(3,4,5),(1,2,3)):
        config = replace(base, n_features=n_features, n_states=n_states, n_mixes=n_mixes)
        metrics = evaluate_cv(df, config)
        row = {**asdict(config), **metrics}
        rows.append(row)
        pd.DataFrame(rows).to_csv(output, index=False)
        print(f'{n_features}/{n_states}/{n_mixes}: {metrics["mean_accuracy"]:.4f}', flush=True)
    return pd.DataFrame(rows).sort_values('mean_accuracy', ascending=False)


def optuna_search(df, base, trials, storage, study_name='b3-mfcc'):
    import optuna
    from optuna.samplers import TPESampler
    from optuna.trial import TrialState

    def objective(trial):
        n_features = trial.suggest_categorical('n_features', [13,26,39])
        c = replace(base,
            n_features=n_features,
            n_states=trial.suggest_int('n_states', 3, 5),
            n_mixes=trial.suggest_int('n_mixes', 1, 3),
            frame_ms=trial.suggest_categorical('frame_ms', [20.,25.,30.]),
            hop_ms=trial.suggest_categorical('hop_ms', [5.,10.,15.]),
            n_mels=trial.suggest_categorical('n_mels', [26,40,64]),
            min_covar=trial.suggest_float('min_covar', 1e-5, 1e-2, log=True),
            delta_width=trial.suggest_categorical('delta_width', [5,7,9])
        )
        result = evaluate_cv(df, c)
        trial.set_user_attr('fold_scores', result['fold_scores'])
        return result['mean_accuracy']

    study = optuna.create_study(direction='maximize',
        sampler=TPESampler(seed=base.random_state),
        storage=storage, study_name=study_name, load_if_exists=True)
    study.optimize(objective, n_trials=trials)
    return study
