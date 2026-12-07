
import numpy as np


class RBFNN:

    def __init__(self, centers, sigma=1.0):
        self.centers = np.asarray(centers, dtype=float)
        self.sigma = sigma
        self.weights = None

    def gaussian(self, X):
        X = np.asarray(X).reshape(-1, 1)

        distances = X - self.centers.reshape(1, -1)

        return np.exp(
            -(distances ** 2) / (2 * self.sigma ** 2)
        )

    def fit(self, X, y):
        phi = self.gaussian(X)
        self.weights = np.linalg.pinv(phi) @ y

    def predict(self, X):
        phi = self.gaussian(X)
        return phi @ self.weights

    def mse(self, X, y):
        predictions = self.predict(X)
        return np.mean((y - predictions) ** 2)

