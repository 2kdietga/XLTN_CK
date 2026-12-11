import logging
import numpy as np
from .fast_gmm_hmm import FastGMMHMM as GMMHMM

class _QuietConvergence(logging.Filter):
    def filter(self, record):
        return not record.getMessage().startswith('Model is not converging.')


logging.getLogger('hmmlearn.base').addFilter(_QuietConvergence())

class WordHMM:
    def __init__(self, config):
        self.config = config
        self.models = {}

    def _new_model(self):
        c = self.config
        if c.covariance_type == 'diag':
            covariance_prior = {'covars_prior': -1.0, 'covars_weight': c.min_covar}
        elif c.covariance_type == 'tied':
            covariance_prior = {'covars_prior': c.min_covar * np.eye(c.feature_dimension),
                                'covars_weight': -(c.n_mixes + c.feature_dimension)}
        elif c.covariance_type == 'full':
            covariance_prior = {
                'covars_prior': c.min_covar * np.eye(c.feature_dimension),
                'covars_weight': -(c.feature_dimension + 1.0),
            }
        else:
            raise ValueError(f'Unsupported covariance type: {c.covariance_type}')
        mixture_prior = {'weights_prior': 1.01, 'means_weight': 1e-3}
        if c.topology == 'ergodic':
            return GMMHMM(n_components=c.n_states, n_mix=c.n_mixes,
                          covariance_type=c.covariance_type, n_iter=c.n_iter, tol=c.tol,
                          min_covar=c.min_covar, random_state=c.random_state,
                          transmat_prior=1.01, verbose=False,
                          **mixture_prior, **covariance_prior)
        model = GMMHMM(n_components=c.n_states, n_mix=c.n_mixes,
                      covariance_type=c.covariance_type, n_iter=c.n_iter, tol=c.tol,
                      min_covar=c.min_covar, random_state=c.random_state,
                      init_params='mcw', params='tmcw', verbose=False,
                      transmat_prior=np.eye(c.n_states) * 0.01
                      + np.diag(np.full(c.n_states - 1, 0.01), 1) + 1.0,
                      **mixture_prior, **covariance_prior)
        model.startprob_ = np.eye(1, c.n_states, 0).ravel()
        model.transmat_ = np.zeros((c.n_states, c.n_states))
        for state in range(c.n_states - 1):
            model.transmat_[state, state:state + 2] = (0.5, 0.5)
        model.transmat_[-1, -1] = 1.0
        return model

    def fit(self, sequences, labels):
        self.models = {}
        for label in sorted(set(labels)):
            parts = [np.asarray(x, dtype=np.float64) for x, y in zip(sequences, labels) if y == label]
            if not parts:
                raise ValueError(f'No training samples for {label}')
            lengths = [len(x) for x in parts]
            model = self._new_model()
            model.covariance_shrinkage = self.config.covariance_shrinkage
            model.fit(np.concatenate(parts, axis=0), lengths)
            self.models[label] = model
        return self

    def predict_one(self, sequence):
        scores = self.score_one(sequence)
        return max(scores, key=scores.get)

    def score_one(self, sequence):
        return {label: float(model.score(sequence)) for label, model in self.models.items()}

    def predict(self, sequences):
        return [self.predict_one(x) for x in sequences]

    def viterbi(self, sequence, label):
        return self.models[label].decode(sequence, algorithm='viterbi')

    def convergence(self):
        return {label: {'log_likelihood': [float(v) for v in model.monitor_.history],
                        'iterations': model.monitor_.iter,
                        'converged': bool(model.monitor_.converged)}
                for label, model in self.models.items()}
