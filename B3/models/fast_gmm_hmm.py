"""Reuse one covariance factorization per state for tied GMM emissions."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from hmmlearn.hmm import GMMHMM


class FastGMMHMM(GMMHMM):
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
