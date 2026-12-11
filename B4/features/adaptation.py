"""Train-only neutral acoustic model for experimental utterance VTLN."""
from dataclasses import replace
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

FACTORS = (0.9, 1.0, 1.1)


def feature_bank(records, config, cache=None):
    from ..data import build_features, feature_key
    cache = {} if cache is None else cache
    bank = []
    for factor in FACTORS:
        current = replace(config, vtln_factor=factor)
        key = feature_key(current, records)
        if key not in cache:
            cache[key] = build_features(records, current)
        bank.append(cache[key])
    return bank


class VTLNSelector:
    """Select a warp by neutral-GMM mean likelihood; never uses validation labels."""
    def fit(self, sequences, seed=42):
        x = np.concatenate(sequences)
        rng = np.random.default_rng(seed)
        if len(x)>15000:
            x = x[rng.choice(len(x),15000,replace=False)]
        self.scaler = StandardScaler().fit(x)
        self.gmm = GaussianMixture(8,covariance_type='diag',reg_covar=.01,
                                   max_iter=50,random_state=seed).fit(self.scaler.transform(x))
        return self

    def transform(self, bank):
        selected, factors = [], []
        for candidates in zip(*bank):
            scores = [self.gmm.score(self.scaler.transform(x)) for x in candidates]
            best = int(np.argmax(scores))
            selected.append(candidates[best]); factors.append(FACTORS[best])
        return selected, factors


def prepare_fold(bank, train_idx, val_idx, labels, config):
    train = [bank[1][i] for i in train_idx]
    val = [bank[1][i] for i in val_idx]
    selector = None
    if config.vtln:
        selector = VTLNSelector().fit(train,config.random_state)
        train,_ = selector.transform([[items[i] for i in train_idx] for items in bank])
        val,_ = selector.transform([[items[i] for i in val_idx] for items in bank])
    targets = list(labels[train_idx])
    if config.warp_augmentation:
        for k in (0,2):
            train.extend(bank[k][i] for i in train_idx)
            targets.extend(labels[train_idx])
    return train, val, np.asarray(targets), selector
