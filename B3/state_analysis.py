"""Post-hoc diagnostics for hidden-state behavior in saved repeated runs.

This module is deliberately separate from model fitting and Optuna. It loads
saved models, decodes the true-vowel model for each utterance, and writes
speaker, time, signal, and feature-space diagnostics under each run directory.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import normalized_mutual_info_score

from .data import extract_speech, load_metadata, build_features

LABELS = ('a', 'e', 'i', 'o', 'u')
DEFAULT_TRAIN = 'data/data_123/NguyenAmHuanLuyen-16k'
DEFAULT_TEST = 'data/data_123/NguyenAmKiemThu-16k'


def _feature_cache_key(config, train, test):
    return (tuple(map(str, train.path)), tuple(map(str, test.path)),
            config.n_features, config.frame_ms, config.hop_ms, config.n_fft,
            config.n_mels, config.pre_emphasis, config.drop_c0,
            config.delta_width)


def _frame_energy_db(path, config):
    """Return windowed frame RMS in dB, aligned with the MFCC extractor."""
    speech, sr = extract_speech(path)
    x = np.asarray(speech, dtype=np.float64)
    if config.pre_emphasis > 0:
        x = np.append(x[0], x[1:] - config.pre_emphasis * x[:-1])
    frame_length = round(sr * config.frame_ms / 1000)
    hop_length = round(sr * config.hop_ms / 1000)
    if len(x) < frame_length:
        raise ValueError(f'Speech segment shorter than one analysis frame: {path}')
    count = 1 + (len(x) - frame_length) // hop_length
    starts = np.arange(count) * hop_length
    frames = np.stack([x[start:start + frame_length] for start in starts])
    window = np.hamming(frame_length)
    rms = np.sqrt(np.mean((frames * window) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-12))


def _decode_records(bundle, train, test, raw_features, energy_cache):
    config = bundle['config']
    model = bundle['model']
    scaler = bundle.get('scaler')
    output = []
    for split, frame in (('train', train), ('test', test)):
        sequences = raw_features[split]
        for i, (row, raw_x) in enumerate(zip(frame.itertuples(index=False), sequences)):
            label = str(row.label)
            wrapper = model.models[label]
            x = scaler.transform(raw_x) if scaler is not None else raw_x
            decoded = wrapper.decode(x)
            states = np.asarray(decoded[1], dtype=int)
            if len(states) != len(raw_x):
                raise ValueError(f'Viterbi length mismatch for {row.path}')
            n_mfcc = 13 - (1 if config.drop_c0 else 0)
            delta = raw_x[:, n_mfcc:2 * n_mfcc]
            delta_norm = np.linalg.norm(delta, axis=1) if delta.shape[1] else np.zeros(len(raw_x))
            energy_key = (str(row.path), config.pre_emphasis, config.frame_ms, config.hop_ms)
            if energy_key not in energy_cache:
                energy_cache[energy_key] = _frame_energy_db(row.path, config)
            energy = energy_cache[energy_key]
            if len(energy) != len(states):
                # The MFCC implementation and this RMS routine should use the
                # same complete-frame convention. Fail loudly if that changes.
                raise ValueError(f'Frame alignment mismatch for {row.path}: '
                                 f'{len(energy)} energy vs {len(states)} states')
            positions = (np.arange(len(states), dtype=float) + 0.5) / len(states)
            for j, state in enumerate(states):
                output.append({
                    'split': split, 'path': str(row.path), 'speaker': str(row.speaker),
                    'vowel': label, 'frame': j, 'n_frames': len(states),
                    'position': positions[j], 'state': int(state),
                    'energy_db': float(energy[j]), 'delta_norm': float(delta_norm[j]),
                    'mfcc': raw_x[j, :n_mfcc].astype(np.float32),
                })
    return output


def _make_plots(frames, out_dir, n_states, vowels=LABELS, projection='pca', max_plot_frames=4000):
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([{k: v for k, v in row.items() if k != 'mfcc'} for row in frames])
    table.to_csv(out_dir / 'decoded_frames.csv', index=False)

    # 1) Speaker x state distribution, one heatmap per vowel.
    fig, axes = plt.subplots(len(vowels), 1, figsize=(max(10, table.speaker.nunique() * .45), 3.0 * len(vowels)), squeeze=False)
    speaker_rows = []
    nmi_rows = []
    for ax, vowel in zip(axes[:, 0], vowels):
        sub = table[table.vowel == vowel]
        counts = pd.crosstab(sub.speaker, sub.state).reindex(columns=range(n_states), fill_value=0)
        proportions = counts.div(counts.sum(axis=1).replace(0, 1), axis=0)
        proportions.to_csv(out_dir / f'speaker_state_{vowel}.csv')
        for speaker, row in proportions.iterrows():
            ent = -np.sum(row[row > 0] * np.log2(row[row > 0]))
            speaker_rows.append({'vowel': vowel, 'speaker': speaker,
                                 'frames': int(counts.loc[speaker].sum()),
                                 'state_entropy_bits': float(ent),
                                 'n_states_used': int((counts.loc[speaker] > 0).sum())})
        nmi_all = normalized_mutual_info_score(sub.speaker, sub.state)
        for split_name in ('all', 'train', 'test'):
            metric_sub = sub if split_name == 'all' else sub[sub.split == split_name]
            if metric_sub.empty:
                continue
            joint = pd.crosstab(metric_sub.speaker, metric_sub.state).reindex(
                columns=range(n_states), fill_value=0).to_numpy(dtype=float)
            total = joint.sum()
            p_joint = joint / total
            p_speaker = p_joint.sum(axis=1)
            h_joint = -np.sum(p_joint[p_joint > 0] * np.log2(p_joint[p_joint > 0]))
            h_speaker = -np.sum(p_speaker[p_speaker > 0] * np.log2(p_speaker[p_speaker > 0]))
            speaker_entropies = []
            for _, speaker_frames in metric_sub.groupby('speaker'):
                p_state = speaker_frames.state.value_counts(normalize=True).to_numpy()
                speaker_entropies.append(float(-np.sum(p_state * np.log2(p_state))))
            nmi_rows.append({'vowel': vowel, 'split': split_name,
                             'speaker_state_nmi': float(normalized_mutual_info_score(
                                 metric_sub.speaker, metric_sub.state)),
                             'state_given_speaker_entropy_bits': float(h_joint - h_speaker),
                             'mean_state_entropy_per_speaker_bits': float(np.mean(speaker_entropies)),
                             'speakers': int(metric_sub.speaker.nunique()),
                             'frames': int(len(metric_sub))})
        im = ax.imshow(proportions.values, aspect='auto', vmin=0, vmax=1, cmap='viridis')
        ax.set_title(f'/{vowel}/ · NMI(speaker,state)={nmi_all:.3f}')
        ax.set_yticks(range(len(proportions.index)), proportions.index)
        ax.set_xticks(range(n_states), [f'S{i}' for i in range(n_states)])
        ax.set_ylabel('Speaker')
        fig.colorbar(im, ax=ax, label='Fraction of speaker frames')
    axes[-1, 0].set_xlabel('Hidden state')
    fig.tight_layout()
    fig.savefig(out_dir / '01_speaker_state_heatmap.png', dpi=160)
    plt.close(fig)
    pd.DataFrame(speaker_rows).to_csv(out_dir / 'speaker_state_entropy.csv', index=False)
    pd.DataFrame(nmi_rows).to_csv(out_dir / 'speaker_state_metrics.csv', index=False)

    # 2) State occupancy by normalized time position.
    bins = np.linspace(0, 1, 21)
    fig, axes = plt.subplots(len(vowels), 1, figsize=(10, 3.0 * len(vowels)), squeeze=False)
    time_tables = []
    for ax, vowel in zip(axes[:, 0], vowels):
        sub = table[table.vowel == vowel]
        all_hist = []
        for state in range(n_states):
            values = sub.loc[sub.state == state, 'position'].to_numpy()
            hist, edges = np.histogram(values, bins=bins)
            denom = hist.sum()
            frac = hist / denom if denom else hist.astype(float)
            all_hist.append(frac)
            ax.plot((edges[:-1] + edges[1:]) / 2, frac, marker='o', ms=3, label=f'S{state}')
            for b, value in enumerate(frac):
                time_tables.append({'vowel': vowel, 'state': state, 'bin_start': edges[b],
                                    'bin_end': edges[b + 1], 'fraction_of_state_frames': value})
        ax.set_title(f'/{vowel}/ · state frame position distribution')
        ax.set_xlim(0, 1)
        ax.set_xlabel('Normalized position in utterance')
        ax.set_ylabel('Fraction of state frames')
        ax.legend(ncol=min(n_states, 5))
    fig.tight_layout()
    fig.savefig(out_dir / '02_time_position.png', dpi=160)
    plt.close(fig)
    pd.DataFrame(time_tables).to_csv(out_dir / 'time_position_distribution.csv', index=False)

    # 3) Frame energy and delta magnitude by hidden state.
    signal_rows = []
    fig, axes = plt.subplots(len(vowels), 2, figsize=(12, 3.1 * len(vowels)), squeeze=False)
    for r, vowel in enumerate(vowels):
        sub = table[table.vowel == vowel]
        energy_data, delta_data = [], []
        for state in range(n_states):
            st = sub[sub.state == state]
            energy_data.append(st.energy_db.to_numpy())
            delta_data.append(st.delta_norm.to_numpy())
            signal_rows.append({'vowel': vowel, 'state': state, 'frames': len(st),
                                'energy_db_mean': float(st.energy_db.mean()) if len(st) else np.nan,
                                'energy_db_std': float(st.energy_db.std()) if len(st) else np.nan,
                                'delta_norm_mean': float(st.delta_norm.mean()) if len(st) else np.nan,
                                'delta_norm_std': float(st.delta_norm.std()) if len(st) else np.nan})
        axes[r, 0].boxplot(energy_data, tick_labels=[f'S{i}' for i in range(n_states)], showfliers=False)
        axes[r, 0].set_title(f'/{vowel}/ · frame RMS level')
        axes[r, 0].set_ylabel('dB (relative to normalized waveform)')
        axes[r, 1].boxplot(delta_data, tick_labels=[f'S{i}' for i in range(n_states)], showfliers=False)
        axes[r, 1].set_title(f'/{vowel}/ · ||ΔMFCC||')
        axes[r, 1].set_ylabel('Delta vector norm')
    fig.tight_layout()
    fig.savefig(out_dir / '03_energy_delta_by_state.png', dpi=160)
    plt.close(fig)
    pd.DataFrame(signal_rows).to_csv(out_dir / 'energy_delta_by_state.csv', index=False)

    # 4) 2-D PCA (optional t-SNE) of raw MFCC coefficients, colored by state
    # and by speaker. This is an exploratory visualization, not a significance test.
    fig, axes = plt.subplots(len(vowels), 2, figsize=(14, 4.0 * len(vowels)), squeeze=False)
    projection_rows = []
    for r, vowel in enumerate(vowels):
        indices = [i for i, row in enumerate(frames) if row['vowel'] == vowel]
        rng = np.random.default_rng(20261210)
        if len(indices) > max_plot_frames:
            indices = sorted(rng.choice(indices, max_plot_frames, replace=False).tolist())
        sub_rows = [frames[i] for i in indices]
        x = np.stack([row['mfcc'] for row in sub_rows])
        states = np.asarray([row['state'] for row in sub_rows])
        speakers = np.asarray([row['speaker'] for row in sub_rows])
        if projection == 'tsne':
            perplexity = min(30, max(2, (len(x) - 1) / 3))
            xy = TSNE(n_components=2, init='pca', learning_rate='auto',
                      perplexity=perplexity, random_state=42).fit_transform(x)
        else:
            xy = PCA(n_components=2, random_state=42).fit_transform(x)
        for panel, (labels, title) in enumerate(((states, 'State'), (speakers, 'Speaker'))):
            unique = sorted(set(labels), key=str)
            colors = plt.get_cmap('tab20', max(len(unique), 1))
            for color_index, category in enumerate(unique):
                mask = labels == category
                axes[r, panel].scatter(xy[mask, 0], xy[mask, 1], s=7, alpha=.55,
                                       color=colors(color_index), label=str(category), rasterized=True)
            axes[r, panel].set_title(f'/{vowel}/ · {projection.upper()} colored by {title}')
            axes[r, panel].set_xlabel(f'{projection.upper()} 1')
            axes[r, panel].set_ylabel(f'{projection.upper()} 2')
            axes[r, panel].legend(markerscale=2, fontsize=7, ncol=2)
        projection_rows.append({'vowel': vowel, 'projection': projection,
                                'frames_plotted': len(x), 'speakers': len(set(speakers)),
                                'states': len(set(states))})
    fig.tight_layout()
    fig.savefig(out_dir / '04_mfcc_projection.png', dpi=160)
    plt.close(fig)
    pd.DataFrame(projection_rows).to_csv(out_dir / 'projection_metadata.csv', index=False)

    summary = {
        'note': ('Frames are decoded by the model for their known vowel. Speaker/state '
                 'association is descriptive and does not establish that a state represents identity.'),
        'projection': projection,
        'split_counts': {str(k): int(v) for k, v in table.groupby('split').path.nunique().items()},
        'vowel_counts': {f'{split}/{vowel}': int(count)
                         for (split, vowel), count in table.groupby(['split', 'vowel']).path.nunique().items()},
        'state_count': int(n_states),
        'speaker_state_nmi': nmi_rows,
    }
    (out_dir / 'analysis_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


def run_analysis(repeated_root, train_root, test_root, vowels='all', projection='pca'):
    repeated_root = Path(repeated_root)
    train = load_metadata(train_root)
    test = load_metadata(test_root)
    run_paths = sorted(repeated_root.glob('*/*/model.joblib'))
    if not run_paths:
        raise FileNotFoundError(f'No saved repeated-run models under {repeated_root}')
    cache = {}
    energy_cache = {}
    selected_vowels = list(LABELS) if vowels == 'all' else [vowels]
    for model_path in run_paths:
        bundle = joblib.load(model_path)
        config = bundle['config']
        key = _feature_cache_key(config, train, test)
        if key not in cache:
            cache[key] = {'train': build_features(train, config),
                          'test': build_features(test, config)}
        decoded = _decode_records(bundle, train, test, cache[key], energy_cache)
        if vowels != 'all':
            decoded = [row for row in decoded if row['vowel'] == vowels]
            # Plot writer expects all vowels, so a single-vowel request keeps a
            # consistent five-panel format and simply emits selected diagnostics.
            if not decoded:
                raise ValueError(f'No frames found for vowel {vowels}')
        target = model_path.parent / 'state_analysis' / (vowels if vowels != 'all' else 'all_vowels')
        _make_plots(decoded, target, config.n_states, vowels=selected_vowels,
                    projection=projection)
        print(f'{model_path.parent}: wrote diagnostics to {target}')


def main():
    parser = argparse.ArgumentParser(description='Post-hoc hidden-state diagnostics for B3 repeated runs')
    parser.add_argument('--repeated-root', default='B3/results_repeated')
    parser.add_argument('--train', default=DEFAULT_TRAIN)
    parser.add_argument('--test', default=DEFAULT_TEST)
    parser.add_argument('--vowel', choices=['all', *LABELS], default='all')
    parser.add_argument('--projection', choices=['pca', 'tsne'], default='pca')
    args = parser.parse_args()
    run_analysis(args.repeated_root, args.train, args.test, args.vowel, args.projection)


if __name__ == '__main__':
    main()
