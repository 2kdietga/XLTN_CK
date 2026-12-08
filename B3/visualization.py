import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .training.cross_validation import LABELS

def plot_confusion(matrix, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap='Blues')
    ax.set(xticks=range(5), yticks=range(5), xticklabels=LABELS, yticklabels=LABELS,
           xlabel='Predicted', ylabel='True')
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha='center', va='center')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

def plot_em(history, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for label in LABELS:
        item = history[label]
        values = item['log_likelihood']
        ax.plot(range(1, len(values) + 1), values,
                label=f'/{label}/: {item["iterations"]} iterations, converged={item["converged"]}')
    ax.set(xlabel='EM iteration', ylabel='Training log-likelihood')
    ax.legend(); fig.tight_layout(); fig.savefig(path); plt.close(fig)

def plot_viterbi(speech, sample_rate, states, prediction, config, path):
    duration = len(speech) / sample_rate
    frame_edges = np.arange(len(states) + 1) * config.hop_ms / 1000
    frame_edges[-1] = min(duration, frame_edges[-1])
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                            gridspec_kw={'height_ratios': [2, 1]})
    axes[0].plot(np.arange(len(speech)) / sample_rate, speech, linewidth=0.5)
    axes[0].set_ylabel('Amplitude')
    axes[1].step(frame_edges, np.r_[states, states[-1]], where='post', linewidth=2)
    axes[1].set(xlabel='Time in speech segment (s)', ylabel='HMM state',
                yticks=range(config.n_states), xlim=(0, duration),
                ylim=(-0.3, config.n_states - 0.7))
    axes[1].grid(axis='x', alpha=0.3)
    fig.suptitle(f'True /{prediction.true_label}/, predicted /{prediction.predicted_label}/, '
                 f'{"correct" if prediction.correct else "incorrect"}')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
