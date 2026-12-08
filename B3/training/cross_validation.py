import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score
from ..data import build_features
from ..models import VowelHMM


def evaluate_cv(df, config, n_splits=5):
    groups = df['speaker'].astype(str).to_numpy()
    labels = df['label'].astype(str).to_numpy()
    sequences = build_features(df, config)
    scores = []
    splitter = GroupKFold(n_splits=n_splits)
    for train_idx, val_idx in splitter.split(np.zeros(len(df)), labels, groups):
        model = VowelHMM(config).fit([sequences[i] for i in train_idx], labels[train_idx])
        pred = model.predict([sequences[i] for i in val_idx])
        scores.append(float(accuracy_score(labels[val_idx], pred)))
    return {'mean_accuracy': float(np.mean(scores)),
            'std_accuracy': float(np.std(scores)), 'fold_scores': scores}
