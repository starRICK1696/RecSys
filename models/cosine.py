import numpy as np


class GenreCosine:
    def __init__(self, features):
        self.features = features

    def fit(self, matrix):
        h = np.asarray(matrix @ self.features)
        self.h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
        self.f = self.features / np.maximum(np.linalg.norm(self.features, axis=1, keepdims=True), 1e-12)
        return self

    def score(self, users, interactions):
        return np.asarray(self.h[users] @ self.f.T, dtype=np.float32)
