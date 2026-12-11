"""Opt-in Bakis GMM-HMM experiment. No default B3 model code is changed."""

import numpy as np
from .fast_gmm_hmm import FastGMMHMM as GMMHMM
from sklearn.mixture import GaussianMixture


class AblationBakisHMM:
    """One vowel model with segmented GMM initialization and tempered Viterbi."""

    def __init__(self, config):
        self.config = config
        self.model = None

    def fit(self, sequences):
        c = self.config
        parts = [np.asarray(seq, dtype=np.float64) for seq in sequences]
        if not parts or any(seq.ndim != 2 or len(seq) == 0 for seq in parts):
            raise ValueError('Expected nonempty feature sequences')
        if any(seq.shape[1] != parts[0].shape[1] for seq in parts):
            raise ValueError('Feature dimensions differ')
        buckets = [[] for _ in range(c.n_states)]
        for seq in parts:
            for state, segment in enumerate(np.array_split(seq, c.n_states)):
                if len(segment):
                    buckets[state].append(segment)
        n_features = parts[0].shape[1]
        means = np.empty((c.n_states, c.n_mixes, n_features))
        covar_shape = (n_features,) if c.covariance_type == 'diag' else (n_features, n_features)
        covars = (np.empty((c.n_states, *covar_shape)) if c.covariance_type == 'tied'
                  else np.empty((c.n_states, c.n_mixes, *covar_shape)))
        weights = np.empty((c.n_states, c.n_mixes))
        for state, segments in enumerate(buckets):
            if not segments:
                raise ValueError(f'No frames for state {state}')
            frames = np.concatenate(segments)
            if len(frames) < c.n_mixes:
                raise ValueError(f'Too few frames for {c.n_mixes} mixtures in state {state}')
            gmm = GaussianMixture(n_components=c.n_mixes, covariance_type=c.covariance_type,
                                  reg_covar=c.min_covar, random_state=c.random_state)
            gmm.fit(frames)
            means[state], covars[state], weights[state] = (
                gmm.means_, gmm.covariances_, gmm.weights_)

        model = GMMHMM(n_components=c.n_states, n_mix=c.n_mixes,
                       covariance_type=c.covariance_type, n_iter=c.n_iter, tol=c.tol,
                       min_covar=c.min_covar, random_state=c.random_state,
                       init_params='', params='stmcw', verbose=False,
                       **({'covars_prior': c.min_covar * np.eye(n_features)}
                          if c.covariance_type in ('tied', 'full') else {}))
        model.startprob_ = np.zeros(c.n_states)
        model.startprob_[0] = 1.0 - c.skip_ratio if c.n_states >= 2 else 1.0
        if c.n_states >= 2:
            model.startprob_[1] = c.skip_ratio
        model.transmat_ = np.zeros((c.n_states, c.n_states))
        duration = max(np.mean([len(seq) for seq in parts]) / c.n_states, 2.0)
        p_leave = 1.0 / duration
        for state in range(c.n_states - 1):
            model.transmat_[state, state] = 1.0 - p_leave
            if state < c.n_states - 2:
                model.transmat_[state, state + 1] = p_leave * (1.0 - c.skip_ratio)
                model.transmat_[state, state + 2] = p_leave * c.skip_ratio
            else:
                model.transmat_[state, state + 1] = p_leave
        model.transmat_[-1, -1] = 1.0
        model.means_, model.covars_, model.weights_ = means, covars, weights
        model.fit(np.concatenate(parts), [len(seq) for seq in parts])
        self.model = model
        return self

    def decode(self, sequence):
        if self.model is None:
            raise ValueError('Model is not fitted')
        x = np.asarray(sequence, dtype=np.float64)
        if x.ndim != 2 or len(x) == 0:
            raise ValueError('Expected a nonempty feature sequence')
        model = self.model
        n_frames, n_states = len(x), self.config.n_states
        with np.errstate(divide='ignore'):
            log_pi = np.log(model.startprob_)
            log_a = np.log(model.transmat_)
        log_b = self.config.alpha * model._compute_log_likelihood(x)
        dp = np.full((n_frames, n_states), -np.inf)
        previous = np.full((n_frames, n_states), -1, dtype=np.int32)
        dp[0] = log_pi + log_b[0]
        for frame in range(1, n_frames):
            for state in range(n_states):
                first = max(0, state - 2)
                candidates = dp[frame - 1, first:state + 1] + log_a[first:state + 1, state]
                winner = int(np.argmax(candidates))
                dp[frame, state] = candidates[winner] + log_b[frame, state]
                previous[frame, state] = first + winner
        end = n_states - 1
        if not (self.config.force_end_state and np.isfinite(dp[-1, end])):
            end = int(np.argmax(dp[-1]))
        score = float(dp[-1, end])
        states = np.empty(n_frames, dtype=np.int32)
        states[-1] = end
        for frame in range(n_frames - 1, 0, -1):
            states[frame - 1] = previous[frame, states[frame]]
        return score, states

    def score(self, sequence):
        return self.decode(sequence)[0]

    def predict(self, sequence):
        return self.decode(sequence)[1]


class AblationVowelHMM:
    """Drop-in replacement for B3's five-vowel VowelHMM interface."""

    def __init__(self, config):
        self.config = config
        self.models = {}

    def fit(self, sequences, labels):
        self.models = {}
        for label in sorted(set(labels)):
            parts = [seq for seq, target in zip(sequences, labels) if target == label]
            self.models[label] = AblationBakisHMM(self.config).fit(parts)
        return self

    def score_one(self, sequence):
        return {label: model.score(sequence) for label, model in self.models.items()}

    def predict_one(self, sequence):
        scores = self.score_one(sequence)
        return max(scores, key=scores.get)

    def predict(self, sequences):
        return [self.predict_one(seq) for seq in sequences]

    def viterbi(self, sequence, label):
        return self.models[label].decode(sequence)

    def convergence(self):
        return {label: {'log_likelihood': [float(v) for v in item.model.monitor_.history],
                        'iterations': item.model.monitor_.iter,
                        'converged': bool(item.model.monitor_.converged)}
                for label, item in self.models.items()}


def activate():
    """Replace only the in-process model references used by the B3 runners."""
    from B3.training import cross_validation
    from B3 import evaluation
    cross_validation.VowelHMM = AblationVowelHMM
    evaluation.VowelHMM = AblationVowelHMM
