"""Mixture of word HMMs with a voice group fixed over the whole utterance.

Groups are learned from training speakers only. Validation speaker IDs and
labels are never used to choose a branch; both branches score each utterance.
"""
from dataclasses import replace

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .ablation_bakis_hmm import AblationWordHMM


class VoiceBranchWordHMM:
    def __init__(self, config):
        self.config = config
        self.branches = []

    def fit(self, sequences, labels, speakers):
        labels, speakers = np.asarray(labels), np.asarray(speakers)
        if len(sequences) != len(labels) or len(labels) != len(speakers):
            raise ValueError('Sequences, labels and speakers must have equal lengths')
        if len(np.unique(speakers)) < 2:
            raise ValueError('Voice branches need at least two training speakers')
        # Equal utterance weights avoid long words dominating speaker profiles.
        profiles = np.asarray([x[:, :13].mean(axis=0) for x in sequences])
        unique = np.unique(speakers)
        means = np.asarray([profiles[speakers == s].mean(axis=0) for s in unique])
        standardized = StandardScaler().fit_transform(means)
        cluster = KMeans(2, n_init=10, random_state=self.config.random_state).fit_predict(standardized)
        self.speaker_groups = {str(s): int(k) for s, k in zip(unique, cluster)}
        assignments = np.asarray([self.speaker_groups[str(s)] for s in speakers])
        self.branches, priors = [], []
        for group in (0, 1):
            chosen = np.flatnonzero(assignments == group)
            if set(labels[chosen]) != set(labels):
                raise ValueError('Each voice branch needs every word in training')
            branch = AblationWordHMM(replace(self.config, voice_branches=False))
            branch.fit([sequences[i] for i in chosen], labels[chosen])
            self.branches.append(branch)
            priors.append(len(chosen) / len(labels))
        self.log_priors = np.log(priors)
        return self

    def score_one(self, sequence):
        scores = [branch.score_one(sequence) for branch in self.branches]
        return {label: float(logsumexp([s[label] + p for s, p in zip(scores, self.log_priors)]))
                for label in scores[0]}

    def predict(self, sequences):
        return [max(scores, key=scores.get) for scores in map(self.score_one, sequences)]

    def viterbi(self, sequence, label):
        paths = [b.viterbi(sequence, label) for b in self.branches]
        best = int(np.argmax([p[0] + prior for p, prior in zip(paths, self.log_priors)]))
        score, states = paths[best]
        return score + self.log_priors[best], states

    def convergence(self):
        return {f'{label} / branch {i}': history for i, branch in enumerate(self.branches)
                for label, history in branch.convergence().items()}
