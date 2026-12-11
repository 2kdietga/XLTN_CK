"""Command-line entry point for the independent B4 recognizer."""

import argparse
import json
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import Config
from .data import load_word_metadata
from .evaluation import cross_validation_report, evaluate_test
from .training.optimization import grid_search


DEFAULT_TRAIN = 'data/data_4/train'
DEFAULT_LABELS = 'data/data_4/labels.csv'


def _timestamped(root):
    path = Path(root) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    path.mkdir(parents=True, exist_ok=True)
    return path


def _read_config(path):
    return Config(**json.loads(Path(path).read_text(encoding='utf-8')))


def _write_config(path, config):
    Path(path).write_text(json.dumps(config.to_dict(), indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Standalone B4 MFCC + GMM-HMM word recognition')
    sub = parser.add_subparsers(dest='command', required=True)

    grid = sub.add_parser('grid', help='Search nStates and nMixes with speaker-separated CV')
    grid.add_argument('--train', default=DEFAULT_TRAIN)
    grid.add_argument('--labels', default=DEFAULT_LABELS)
    grid.add_argument('--config-json', default='B4/configs/recommended.json',
                      help='Single-GMM-HMM base configuration JSON')
    grid.add_argument('--out', default='B4/results/grid')
    grid.add_argument('--states', nargs='+', type=int, default=[3, 4, 5])
    grid.add_argument('--mixes', nargs='+', type=int, default=[1, 2, 3])
    grid.add_argument('--topologies', nargs='+',
                      choices=['left-right', 'ergodic', 'bakis_tempered'],
                      default=['bakis_tempered'])
    grid.add_argument('--covariances', nargs='+', choices=['diag', 'tied'], default=None)
    grid.add_argument('--folds', type=int, default=5)
    grid.add_argument('--n-iter', type=int, default=None)
    grid.add_argument('--seed', type=int, default=None)

    final = sub.add_parser('final', help='Fit selected B4 config and score supplied test files')
    final.add_argument('--train', default=DEFAULT_TRAIN)
    final.add_argument('--test', required=True)
    final.add_argument('--labels', default=DEFAULT_LABELS)
    final.add_argument('--config-json', default='B4/configs/recommended.json')
    final.add_argument('--out', default='B4/results/final')
    final.add_argument('--seed', type=int, default=42)

    report = sub.add_parser('cv-report', help='Write out-of-fold errors for a saved B4 config')
    report.add_argument('--train', default=DEFAULT_TRAIN)
    report.add_argument('--labels', default=DEFAULT_LABELS)
    report.add_argument('--config-json', default='B4/configs/recommended.json')
    report.add_argument('--out', default='B4/results/cv_diagnostics')
    report.add_argument('--folds', type=int, default=5)

    args = parser.parse_args()
    if args.command == 'grid':
        if args.folds < 2 or (args.n_iter is not None and args.n_iter < 1):
            parser.error('--folds must be >= 2 and --n-iter must be positive')
        if not args.states or any(value < 1 for value in args.states):
            parser.error('--states must contain positive integers')
        if not args.mixes or any(value < 1 or value > 3 for value in args.mixes):
            parser.error('--mixes values must be 1, 2, or 3')
        base = _read_config(args.config_json)
        if base.n_features != 39 or base.drop_c0:
            parser.error('B4 grid requires 39 MFCC/delta/delta-delta dimensions')
        overrides = {}
        if args.n_iter is not None:
            overrides['n_iter'] = args.n_iter
        if args.seed is not None:
            overrides['random_state'] = args.seed
        base = Config(**{**base.to_dict(), **overrides})
        train = load_word_metadata(args.train, args.labels)
        out = _timestamped(args.out)
        results = grid_search(
            train, base, args.states, args.mixes, args.topologies,
            args.covariances or [base.covariance_type], n_splits=args.folds,
            output=out / 'grid_results.csv')
        results.to_csv(out / 'grid_ranking.csv', index=False)
        if results.empty:
            raise RuntimeError('All B4 grid configurations failed')
        best = results.iloc[0]
        config_values = {}
        for item in fields(Config):
            value = best[item.name]
            if item.default is None and pd.isna(value):
                value = None
            config_values[item.name] = value.item() if hasattr(value, 'item') else value
        selected = Config(**config_values)
        _write_config(out / 'best_config.json', selected)
        summary_columns = ['n_states', 'n_mixes', 'searched_topology',
                           'covariance_type', 'mean_accuracy', 'std_accuracy']
        results[summary_columns].to_csv(out / 'grid_summary.csv', index=False)
        print(results[summary_columns].head(10).to_string(index=False))
        print(f'Best config: {out / "best_config.json"}')
        print(f'Grid output: {out}')
    elif args.command == 'final':
        train = load_word_metadata(args.train, args.labels)
        test = load_word_metadata(args.test, args.labels)
        config = _read_config(args.config_json)
        out = _timestamped(args.out)
        _write_config(out / 'config.json', config)
        predictions = evaluate_test(train, test, config, out, seed=args.seed)
        print(f'Test accuracy: {predictions.correct.mean():.2%} '
              f'({predictions.correct.sum()}/{len(predictions)})')
        print(f'Final output: {out}')
    else:
        train = load_word_metadata(args.train, args.labels)
        config = _read_config(args.config_json)
        out = _timestamped(args.out)
        _write_config(out / 'config.json', config)
        predictions = cross_validation_report(
            train, config, out, n_splits=args.folds)
        print(f'OOF accuracy: {predictions.correct.mean():.2%} '
              f'({predictions.correct.sum()}/{len(predictions)})')
        print(f'CV report: {out}')


if __name__ == '__main__':
    main()
