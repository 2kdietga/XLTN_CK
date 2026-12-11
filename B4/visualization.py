import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_grid(results, out):
    """Accuracy/state/mixture visualization required for model selection."""
    from pathlib import Path
    for (topology, covariance), rows in results.groupby(['searched_topology', 'covariance_type']):
        table = rows.pivot(index='n_states', columns='n_mixes', values='mean_accuracy').sort_index()
        fig, ax = plt.subplots(figsize=(7, 5))
        values = table.to_numpy(float) * 100
        picture = ax.imshow(np.ma.masked_invalid(values), cmap='viridis', vmin=0, vmax=100, aspect='auto')
        ax.set(xticks=range(len(table.columns)), xticklabels=table.columns,
               yticks=range(len(table.index)), yticklabels=table.index,
               xlabel='Mixtures per MFCC state',
               ylabel='States per word HMM',
               title=f'Speaker-separated CV accuracy: {topology}, {covariance}')
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                ax.text(j, i, f'{values[i,j]:.2f}%' if np.isfinite(values[i,j]) else 'failed',
                        ha='center', va='center', color='white' if values[i,j]<65 else 'black')
        fig.colorbar(picture, ax=ax, label='Accuracy (%)')
        fig.tight_layout();fig.savefig(Path(out)/f'grid_{topology}_{covariance}.png',dpi=160);plt.close(fig)


def plot_confusion(matrix, labels, path):
    size = max(12, len(labels) * 0.32)
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(matrix, cmap='Blues', aspect='auto')
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)),
           xticklabels=labels, yticklabels=labels,
           xlabel='Predicted word', ylabel='True word')
    ax.tick_params(axis='x', labelrotation=90, labelsize=5)
    ax.tick_params(axis='y', labelsize=5)
    fig.colorbar(image, ax=ax, label='Count')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_em(history, path):
    labels = sorted(history)
    columns = 4
    rows = int(np.ceil(len(labels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(16, rows * 2.4), squeeze=False)
    for ax, label in zip(axes.ravel(), labels):
        values = history[label]['log_likelihood']
        ax.plot(range(1, len(values) + 1), values)
        ax.set_title(label, fontsize=8)
        ax.set_xlabel('EM iteration')
        ax.set_ylabel('Log-likelihood')
    for ax in axes.ravel()[len(labels):]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_viterbi(speech, sample_rate, states, prediction, config, path):
    duration = len(speech) / sample_rate
    frame_edges = np.arange(len(states) + 1) * config.hop_ms / 1000
    frame_edges[-1] = min(duration, frame_edges[-1])
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                            gridspec_kw={'height_ratios': [2, 1]})
    axes[0].plot(np.arange(len(speech)) / sample_rate, speech, linewidth=.5)
    axes[0].set_ylabel('Amplitude')
    axes[1].step(frame_edges, np.r_[states, states[-1]], where='post', linewidth=2)
    axes[1].set(xlabel='Time (s)', ylabel='HMM state',
                yticks=range(config.n_states), xlim=(0, duration),
                ylim=(-.3, config.n_states - .7))
    axes[1].grid(axis='x', alpha=.3)
    fig.suptitle(f'True: {prediction.true_label}; predicted: {prediction.predicted_label}; '
                 f'{"correct" if prediction.correct else "incorrect"}')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
