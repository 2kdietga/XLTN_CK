import argparse
import json
from dataclasses import replace, asdict
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from .config import Config
from .data import load_metadata, build_features
from .models import VowelHMM
from .training.cross_validation import evaluate_cv
from .training.optimization import grid_search, optuna_search

DEFAULT_TRAIN = 'data/data_123/NguyenAmHuanLuyen-16k'
DEFAULT_TEST = 'data/data_123/NguyenAmKiemThu-16k'

def main():
    parser = argparse.ArgumentParser(description='B3 modular MFCC + GMM-HMM')
    parser.add_argument('command', choices=['baseline','grid','optuna','final'])
    parser.add_argument('--train', default=DEFAULT_TRAIN)
    parser.add_argument('--test', default=DEFAULT_TEST)
    parser.add_argument('--out', default='B3/results')
    parser.add_argument('--trials', type=int, default=30)
    parser.add_argument('--n-features', type=int, choices=[13,26,39], default=13)
    parser.add_argument('--states', type=int, default=3)
    parser.add_argument('--mixes', type=int, default=1)
    parser.add_argument('--config-json', help='JSON config from selected CV/Optuna result')
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    config = Config(n_features=args.n_features, n_states=args.states, n_mixes=args.mixes)
    if args.config_json:
        config = Config(**json.loads(Path(args.config_json).read_text(encoding='utf-8')))
    train = load_metadata(args.train)
    if args.command == 'baseline':
        print(json.dumps(evaluate_cv(train, config), indent=2))
    elif args.command == 'grid':
        best = grid_search(train, config, out/'grid_results.csv')
        print(best.head(5).to_string(index=False))
    elif args.command == 'optuna':
        study = optuna_search(train, config, args.trials,
                              'sqlite:///'+(out/'optuna.db').resolve().as_posix())
        print('Best CV accuracy:', study.best_value)
        print('Best parameters:', study.best_params)
        selected = replace(config, **study.best_params)
        (out/'best_config.json').write_text(json.dumps(asdict(selected), indent=2), encoding='utf-8')
        study.trials_dataframe().to_csv(out/'optuna_trials.csv', index=False)
    else:
        test = load_metadata(args.test)
        x_train = build_features(train, config)
        x_test = build_features(test, config)
        model = VowelHMM(config).fit(x_train, train['label'].to_numpy())
        pred = model.predict(x_test)
        labels = sorted(set(train['label']))
        print('Test accuracy:', accuracy_score(test['label'], pred))
        print('Confusion matrix:\n', confusion_matrix(test['label'], pred, labels=labels))
        result = test.copy(); result['prediction'] = pred
        result['correct'] = result['label'] == result['prediction']
        result.to_csv(out/'test_predictions.csv', index=False)
        joblib.dump({'config':config, 'model':model}, out/'model.joblib')
        (out/'em_history.json').write_text(json.dumps(model.convergence()), encoding='utf-8')
        # Deterministic 5 test samples for Viterbi reporting.
        samples = []
        for i in range(min(5, len(test))):
            label = pred[i]
            logp, states = model.viterbi(x_test[i], label)
            samples.append({'path':str(test.iloc[i]['path']), 'predicted':label,
                            'log_probability':float(logp), 'states':states.tolist()})
        (out/'viterbi_samples.json').write_text(json.dumps(samples, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
