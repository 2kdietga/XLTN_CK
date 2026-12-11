"""Reproducible full-CV ablations; all results stay in one research directory."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from .config import Config
from .data import load_word_metadata
from .training.cross_validation import evaluate_cv, folds_for


def candidates():
    base = Config(n_states=3, n_mixes=2, covariance_type='tied', n_iter=30)
    return {
        'baseline': base,
        'vtln': replace(base, vtln=True),
        'warp_augmentation': replace(base, warp_augmentation=True),
        'c0': replace(base, normalization='c0'),
        'cmn_half': replace(base, normalization='cmn', cmn_strength=0.5),
        'cmn': replace(base, normalization='cmn'),
        'cmvn': replace(base, normalization='cmvn'),
        'preemphasis': replace(base, pre_emphasis=0.97),
        'primary_vad': replace(base, vad_region='primary'),
        'forward': replace(base, score_mode='forward'),
    }


def run(names, out, seed=42):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = load_word_metadata('data/data_4/train')
    folds = folds_for(records, 5)
    split = [{
        'fold': n,
        'train_speakers': sorted(records.iloc[tr].speaker.unique()),
        'validation_speakers': sorted(records.iloc[va].speaker.unique()),
        'train_files': len(tr), 'validation_files': len(va),
    } for n, (tr, va) in enumerate(folds, 1)]
    (out / 'folds.json').write_text(json.dumps(split, indent=2), encoding='utf-8')
    cache = {}
    progress = tqdm(names, desc='B4 research', unit='experiment')
    for name in progress:
        progress.set_description(f'B4 {name}')
        config = replace(candidates()[name], random_state=seed)
        directory = out / name
        directory.mkdir(exist_ok=True)
        config_json = json.dumps(config.to_dict(), indent=2)
        if (directory / 'metrics.json').exists():
            if (directory / 'config.json').read_text(encoding='utf-8') != config_json:
                raise ValueError(f'Refusing to overwrite different experiment {directory}')
            print(f'{name}: already completed', flush=True)
            continue
        (directory / 'config.json').write_text(config_json, encoding='utf-8')
        print(f'{name}: FULL 5 folds, 1040 files, max {config.n_iter} EM iterations', flush=True)
        start = perf_counter()
        try:
            result = evaluate_cv(records, config, folds=folds, predictions=True,
                                 feature_cache=cache,
                                 on_fold=lambda n, acc: (progress.set_postfix(
                                     fold=f'{n}/5', accuracy=f'{acc:.2%}'),
                                     tqdm.write(f'{name}: fold {n}/5: {acc:.2%}')))
            predictions = result.pop('predictions')
            predictions.to_csv(directory / 'oof_predictions.csv', index=False)
            predictions.groupby('speaker').correct.agg(['sum','count','mean']).to_csv(directory / 'by_speaker.csv')
            predictions.groupby('true_label').correct.agg(['sum','count','mean']).to_csv(directory / 'by_word.csv')
            (predictions[~predictions.correct].groupby(['true_label','predicted_label']).size()
             .sort_values(ascending=False).rename('count').to_csv(directory / 'confusions.csv'))
            result.update(status='ok', elapsed_seconds=perf_counter()-start,
                          total=len(predictions), correct=int(predictions.correct.sum()))
        except (ValueError, np.linalg.LinAlgError) as exc:
            result = dict(status='failed', error=str(exc), elapsed_seconds=perf_counter()-start)
        (directory / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(name, result, flush=True)
        progress.set_postfix(accuracy=f'{result["mean_accuracy"]:.2%}'
                             if result['status'] == 'ok' else 'failed')
        rows = []
        for path in out.glob('*/metrics.json'):
            rows.append({'experiment':path.parent.name, **json.loads(path.read_text())})
        pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiments', nargs='+', choices=list(candidates()), default=['baseline'])
    parser.add_argument('--out', default='B4/results/research/gmm_hmm_20261211')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    run(args.experiments, args.out, args.seed)
