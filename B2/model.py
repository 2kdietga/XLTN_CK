"""Tạo mẫu và tự cài đặt so khớp Euclidean."""

import numpy as np
from sklearn.cluster import KMeans

from .config import RANDOM_STATE, VOWELS


def train_mean_model(train_records):
    """Trả về 5 mẫu, mỗi mẫu có shape (1, 13)."""
    model = {}

    for vowel in VOWELS:
        speaker_vectors = np.stack([
            record["mean"]
            for record in train_records
            if record["label"] == vowel
        ])

        model[vowel] = speaker_vectors.mean(axis=0, keepdims=True)

    return model


def train_kmeans_model(train_records, k):
    """Trả về 5 bộ mẫu, mỗi bộ có shape (K, 13)."""
    model = {}

    for vowel in VOWELS:
        all_frames = np.concatenate([
            record["frames"]
            for record in train_records
            if record["label"] == vowel
        ], axis=0)

        kmeans = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10,
            max_iter=300,
        )

        kmeans.fit(all_frames)
        model[vowel] = kmeans.cluster_centers_.copy()

    return model


def predict(vector, model):
    """Tính toàn bộ 5 hoặc 5*K khoảng cách và lấy mẫu gần nhất."""
    best_label = None
    best_distance = float("inf")

    for vowel in VOWELS:
        for center in model[vowel]:
            # Tự tính khoảng cách Euclidean theo yêu cầu đề.
            distance = float(np.sqrt(np.sum((vector - center) ** 2)))

            if distance < best_distance:
                best_distance = distance
                best_label = vowel

    return best_label, best_distance