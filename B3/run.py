import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from .config import Config
from .data import load_metadata
from .evaluation import evaluate_test, validate
from .training.cross_validation import evaluate_cv, folds_for
from .training.optimization import grid_search, optimize_top_k

DEFAULT_TRAIN = 'data/data_123/NguyenAmHuanLuyen-16k'
DEFAULT_TEST = 'data/data_123/NguyenAmKiemThu-16k'

def main():
    parser = argparse.ArgumentParser(description='B3 modular MFCC + GMM-HMM')
    parser.add_argument('command', choices=['baseline', 'grid', 'optuna', 'final', 'optimize'])
    parser.add_argument('--train', default=DEFAULT_TRAIN)
    parser.add_argument('--test', default=DEFAULT_TEST)
    parser.add_argument('--out', default='B3/results')
    parser.add_argument('--trials', type=int, default=30)
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--topology', choices=['left-right', 'ergodic'],
                        help='HMM topology (default: left-right)')
    parser.add_argument('--n-features', type=int, choices=[13, 26, 39], default=13)
    parser.add_argument('--states', type=int, default=3)
    parser.add_argument('--mixes', type=int, default=1)
    parser.add_argument('--config-json')
    args = parser.parse_args()
    if args.trials < 1 or args.top_k < 1 or args.top_k > 27:
        parser.error('--trials must be positive and --top-k must be between 1 and 27')
    config = Config(topology=args.topology or 'left-right', n_features=args.n_features, n_states=args.states,
                    n_mixes=args.mixes, random_state=args.seed)
    if args.config_json:
        values = json.loads(Path(args.config_json).read_text(encoding='utf-8'))
        if args.topology:
            values['topology'] = args.topology
        config = Config(**values)
    train = load_metadata(args.train)
    out = Path(args.out)
    if args.command == 'optimize':
        out = out / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=True)
    if args.command == 'baseline':
        print(json.dumps(evaluate_cv(train, config), indent=2))
    elif args.command == 'grid':
        print(grid_search(train, config, out / 'grid_results.csv').head(5).to_string(index=False))
    elif args.command in ('optuna', 'optimize'):
        folds = folds_for(train)
        if args.command == 'optimize':
            top = grid_search(train, config, out / 'grid_results.csv').head(args.top_k)
        else:
            import pandas as pd
            top = pd.DataFrame([asdict(config)])
        if top.empty:
            raise RuntimeError('Grid search produced no successful configuration')
        top.to_csv(out / 'grid_top_k.csv', index=False)
        selected = optimize_top_k(train, top, config, args.trials, out, folds)
        print('Best configuration:', selected)
        if args.command == 'optimize':
            validate(train, selected, out / 'validation', folds)
            test = load_metadata(args.test)
            evaluate_test(train, test, selected, out / 'final', args.seed)
            print('Results:', out)
    else:
        test = load_metadata(args.test)
        evaluate_test(train, test, config, out, args.seed)
        print('Results:', out)

if __name__ == '__main__':
    main()
