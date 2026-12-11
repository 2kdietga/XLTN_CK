"""Standalone Bakis GMM-HMM experiment for B4 word recognition."""

import numpy as np
from .fast_gmm_hmm import FastGMMHMM as GMMHMM
from sklearn.mixture import GaussianMixture


class AblationBakisHMM:
    """One word model with segmented GMM initialization and Bakis decoding."""

    def __init__(self, config):
        self.config = config
        self.model = None

    def fit(self, sequences, covariance_target=None):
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

        if c.covariance_type == 'diag':
            # hmmlearn's diagonal default is covars_prior=-1.5,
            # covars_weight=0. Its M-step denominator then equals component
            # occupancy, so a dead mixture gives 0/0. Keep a positive
            # pseudo-count in that case.
            covariance_prior = {'covars_prior': -1.0,
                                'covars_weight': max(float(c.min_covar), 1e-3)}
        elif c.covariance_type == 'tied':
            # Ensure an empty state's denominator remains positive while the
            # diagonal prior keeps the shared covariance positive definite.
            covariance_prior = {
                'covars_prior': c.min_covar * np.eye(n_features),
                'covars_weight': -(n_features + 1.0),
            }
        elif c.covariance_type == 'full':
            covariance_prior = {
                'covars_prior': c.min_covar * np.eye(n_features),
                'covars_weight': -(n_features + 1.0),
            }
        else:
            covariance_prior = {}

        model = GMMHMM(n_components=c.n_states, n_mix=c.n_mixes,
                       covariance_type=c.covariance_type, n_iter=c.n_iter, tol=c.tol,
                       min_covar=c.min_covar, random_state=c.random_state,
                       # A Dirichlet prior > 1 prevents a mixture that receives
                       # zero posterior mass in an EM step from becoming an
                       # exact zero-weight component (and causing 0/0 NaNs in
                       # hmmlearn's next covariance update).
                       weights_prior=1.05,
                       # Keep the mean update defined when a component has no
                       # assigned frames in a short word/state segment.
                       means_weight=1e-3,
                       init_params='', params='stmcw', verbose=False,
                       **covariance_prior)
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
        model.covariance_shrinkage = c.covariance_shrinkage
        model.covariance_target = covariance_target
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
        from hmmlearn import _hmmc
        log_b = np.ascontiguousarray(self.config.alpha * model._compute_log_likelihood(x))
        # Same allowed predecessor states as the original Python recurrence.
        transitions = np.triu(np.tril(model.transmat_, 2))
        if self.config.force_end_state:
            constrained = log_b.copy()
            constrained[-1, :-1] = -np.inf
            score, states = _hmmc.viterbi(model.startprob_, transitions, constrained)
            if np.isfinite(score):
                return float(score), states
        score, states = _hmmc.viterbi(model.startprob_, transitions, log_b)
        return float(score), states

    def score(self, sequence):
        if self.config.score_mode == 'viterbi':
            return self.decode(sequence)[0]
        from hmmlearn import _hmmc
        model = self.model
        emissions = np.ascontiguousarray(self.config.alpha * model._compute_log_likelihood(sequence))
        if self.config.force_end_state:
            constrained = emissions.copy()
            constrained[-1, :-1] = -np.inf
            score, _ = _hmmc.forward_log(model.startprob_, model.transmat_, constrained)
            if np.isfinite(score):
                return float(score)
        score, _ = _hmmc.forward_log(model.startprob_, model.transmat_, emissions)
        return float(score)

    def predict(self, sequence):
        return self.decode(sequence)[1]

    def score_many(self, sequences):
        """Batch Gaussian emissions while keeping HMM recurrences per file."""
        from hmmlearn import _hmmc
        if not sequences:
            return []
        lengths = [len(x) for x in sequences]
        if min(lengths) == 0:
            raise ValueError('Empty feature sequence')
        emissions = self.config.alpha * self.model._compute_log_likelihood(np.concatenate(sequences))
        trans = (np.triu(np.tril(self.model.transmat_, 2))
                 if self.config.score_mode == 'viterbi' else self.model.transmat_)
        decoder = _hmmc.viterbi if self.config.score_mode == 'viterbi' else _hmmc.forward_log
        scores, start = [], 0
        for length in lengths:
            current = np.ascontiguousarray(emissions[start:start+length])
            start += length
            score = -np.inf
            if self.config.force_end_state:
                constrained = current.copy()
                constrained[-1, :-1] = -np.inf
                score = decoder(self.model.startprob_, trans, constrained)[0]
            if not np.isfinite(score):
                score = decoder(self.model.startprob_, trans, current)[0]
            scores.append(float(score))
        return scores


class AblationWordHMM:
    """Bakis word recognizer with mixture and covariance regularization."""

    def __init__(self, config):
        self.config = config
        self.models = {}

    def fit(self, sequences, labels):
        self.models = {}
        covariance_target = None
        if self.config.pooled_covariance:
            if self.config.covariance_type != 'tied':
                raise ValueError('Pooled covariance currently requires tied covariance')
            dimension = sequences[0].shape[1]
            scatter = np.zeros((self.config.n_states, dimension, dimension))
            counts = np.zeros(self.config.n_states)
            # Pool within-word/state residuals, not word means. All inputs here
            # belong to the training fold; validation cannot affect the target.
            for label in sorted(set(labels)):
                parts = [np.array_split(seq, self.config.n_states)
                         for seq, target in zip(sequences, labels) if target == label]
                for state in range(self.config.n_states):
                    frames = np.concatenate([part[state] for part in parts])
                    residual = frames - frames.mean(axis=0)
                    scatter[state] += residual.T @ residual
                    counts[state] += len(frames)
            covariance_target = scatter / counts[:, None, None]
            covariance_target += self.config.min_covar * np.eye(dimension)
        for label in sorted(set(labels)):
            parts = [seq for seq, target in zip(sequences, labels) if target == label]
            self.models[label] = AblationBakisHMM(self.config).fit(parts, covariance_target)
        return self

    def score_one(self, sequence):
        return {label: model.score(sequence) for label, model in self.models.items()}

    def score_many(self, sequences):
        rows = [{} for _ in sequences]
        for label, model in self.models.items():
            for row, score in zip(rows, model.score_many(sequences)):
                row[label] = score
        return rows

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


