import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import B4Config
from .data import load_word_metadata
from .evaluation import cross_validation_report, evaluate_test
from .search import grid_search

DEFAULT_TRAIN = 'data/data_4/train'
DEFAULT_LABELS = 'data/data_4/labels.csv'


def main():
    parser = argparse.ArgumentParser(description='B4 isolated-word MFCC + GMM-HMM')
    sub = parser.add_subparsers(dest='command', required=True)

    grid = sub.add_parser('grid', help='Grid-search nStates and nMixes with speaker-separated CV')
    grid.add_argument('--train', default=DEFAULT_TRAIN)
    grid.add_argument('--labels', default=DEFAULT_LABELS)
    grid.add_argument('--out', default='B4/results_grid')
    grid.add_argument('--states', nargs='+', type=int, default=[3, 4, 5],
                      help='nStates values to evaluate (default: 3 4 5)')
    grid.add_argument('--mixes', nargs='+', type=int, default=[1, 2, 3],
                      help='nMixes values to evaluate (default: 1 2 3)')
    grid.add_argument('--topologies', nargs='+', choices=['left-right', 'ergodic', 'bakis_tempered'],
                      default=['left-right'], help='HMM topologies to compare')
    grid.add_argument('--covariances', nargs='+', choices=['diag', 'tied'], default=['diag'],
                      help='Covariance types to compare')
    grid.add_argument('--folds', type=int, default=5)
    grid.add_argument('--n-iter', type=int, default=100)
    grid.add_argument('--seed', type=int, default=42)

    final = sub.add_parser('final', help='Fit selected config on full train and evaluate supplied test')
    final.add_argument('--train', default=DEFAULT_TRAIN)
    final.add_argument('--test', required=True)
    final.add_argument('--labels', default=DEFAULT_LABELS)
    final.add_argument('--config-json', required=True)
    final.add_argument('--out', default='B4/results_final')
    final.add_argument('--seed', type=int, default=42)

    report = sub.add_parser('cv-report', help='Generate out-of-fold errors for a saved configuration')
    report.add_argument('--train', default=DEFAULT_TRAIN)
    report.add_argument('--labels', default=DEFAULT_LABELS)
    report.add_argument('--config-json', required=True)
    report.add_argument('--out', default='B4/cv_diagnostics')
    report.add_argument('--folds', type=int, default=5)

    args = parser.parse_args()
    if args.command == 'grid':
        if args.folds < 2 or args.n_iter < 1:
            parser.error('--folds must be >= 2 and --n-iter must be positive')
        if not args.states or any(s < 1 for s in args.states):
            parser.error('--states must contain positive integers')
        if not args.mixes or any(m < 1 or m > 3 for m in args.mixes):
            parser.error('--mixes values must be 1, 2, or 3')
        train = load_word_metadata(args.train, args.labels)
        out = Path(args.out) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out.mkdir(parents=True, exist_ok=True)
        base = B4Config(n_features=39, n_fft=512, frame_ms=25.0,
                        hop_ms=10.0, n_iter=args.n_iter, random_state=args.seed)
        results = grid_search(train, base, args.states, args.mixes,
                              folds=args.folds, out_csv=out / 'grid_results.csv',
                              topologies=args.topologies, covariances=args.covariances)
        results.to_csv(out / 'grid_ranking.csv', index=False)
        successful = results[results.status == 'ok']
        if successful.empty:
            raise RuntimeError('All B4 grid-search configurations failed')
        best_row = successful.iloc[0]
        best_topology = str(best_row.topology)
        best = B4Config(n_states=int(best_row.n_states), n_mixes=int(best_row.n_mixes),
                        topology='left-right' if best_topology == 'bakis_tempered' else best_topology,
                        ablation_mode='bakis_tempered' if best_topology == 'bakis_tempered' else 'none',
                        covariance_type=str(best_row.covariance_type),
                        n_iter=args.n_iter, random_state=args.seed)
        (out / 'best_config.json').write_text(json.dumps(best.to_dict(), indent=2), encoding='utf-8')
        print(results.head(10).to_string(index=False))
        print(f'Best configuration saved to {out / "best_config.json"}')
        print(f'Grid results: {out}')
    elif args.command == 'final':
        train = load_word_metadata(args.train, args.labels)
        test = load_word_metadata(args.test, args.labels)
        values = json.loads(Path(args.config_json).read_text(encoding='utf-8'))
        config = B4Config(**values)
        output = Path(args.out)
        predictions = evaluate_test(train, test, config, output, seed=args.seed)
        print(f'Test accuracy: {predictions.correct.mean():.2%} '
              f'({predictions.correct.sum()}/{len(predictions)})')
        print(f'Final results: {output}')
    else:
        train = load_word_metadata(args.train, args.labels)
        values = json.loads(Path(args.config_json).read_text(encoding='utf-8'))
        config = B4Config(**values)
        predictions = cross_validation_report(train, config, args.out, n_splits=args.folds)
        print(f'OOF accuracy: {predictions.correct.mean():.2%} ({predictions.correct.sum()}/{len(predictions)})')
        print(f'Diagnostics: {args.out}')


if __name__ == '__main__':
    main()
