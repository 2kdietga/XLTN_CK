"""Reuse one covariance factorization per state for tied GMM emissions."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from hmmlearn.hmm import GMMHMM


class FastGMMHMM(GMMHMM):
    def _init(self, X, lengths=None):
        initialized = all(hasattr(self, name) for name in
                          ('means_', 'covars_', 'weights_'))
        if initialized and not any(letter in self.init_params for letter in 'mcw'):
            # hmmlearn still runs several KMeans fits even when their results
            # will be discarded. Segmented initialization already supplies these.
            super(GMMHMM, self)._init(X, lengths=lengths)
            self._init_covar_priors()
            self._fix_priors_shape()
        else:
            super()._init(X, lengths)

    # Set by the word-model factory. Zero preserves existing experiments.
    covariance_shrinkage = 0.0
    covariance_target = None

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        strength = self.covariance_shrinkage
        if strength and self.covariance_type in ('tied', 'full'):
            if self.covariance_target is not None:
                self.covars_ = ((1 - strength) * self.covars_
                                + strength * self.covariance_target)
                return
            # Shrink uncertain correlations, preserving every marginal variance.
            # All sufficient statistics are from this fold's training frames.
            diagonal = np.diagonal(self.covars_, axis1=-2, axis2=-1).copy()
            self.covars_ *= 1.0 - strength
            index = np.arange(self.n_features)
            self.covars_[..., index, index] = np.maximum(diagonal, self.min_covar)

    def _compute_log_weighted_gaussian_densities(self, X, i_comp):
        if self.covariance_type != 'tied':
            return super()._compute_log_weighted_gaussian_densities(X, i_comp)
        means = self.means_[i_comp]
        factor = cholesky(self.covars_[i_comp], lower=True)
        # All mixtures of this state share the same whitening transform.
        values = solve_triangular(factor, np.concatenate((X, means)).T, lower=True).T
        delta = values[:len(X), None, :] - values[len(X):][None, :, :]
        log_det = 2 * np.log(np.diag(factor)).sum()
        density = -0.5 * (np.sum(delta * delta, axis=2)
                          + X.shape[1] * np.log(2 * np.pi) + log_det)
        with np.errstate(divide='ignore'):
            return density + np.log(self.weights_[i_comp])
