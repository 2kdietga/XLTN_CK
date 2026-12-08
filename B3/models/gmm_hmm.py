import numpy as np
from hmmlearn.hmm import GMMHMM

class VowelHMM:
    def __init__(self, config):
        self.config = config
        self.models = {}

    def _new_model(self):
        c = self.config
        return GMMHMM(n_components=c.n_states, n_mix=c.n_mixes,
                      covariance_type='diag', n_iter=c.n_iter, tol=c.tol,
                      min_covar=c.min_covar, random_state=c.random_state,
                      verbose=False)

    def fit(self, sequences, labels):
        self.models = {}
        for label in sorted(set(labels)):
            parts = [np.asarray(x, dtype=np.float64) for x, y in zip(sequences, labels) if y == label]
            if not parts:
                raise ValueError(f'No training samples for {label}')
            lengths = [len(x) for x in parts]
            model = self._new_model()
            model.fit(np.concatenate(parts, axis=0), lengths)
            self.models[label] = model
        return self

    def predict_one(self, sequence):
        scores = {label: model.score(sequence) for label, model in self.models.items()}
        return max(scores, key=scores.get)

    def predict(self, sequences):
        return [self.predict_one(x) for x in sequences]

    def viterbi(self, sequence, label):
        return self.models[label].decode(sequence, algorithm='viterbi')

    def convergence(self):
        return {label: list(model.monitor_.history) for label, model in self.models.items()}
