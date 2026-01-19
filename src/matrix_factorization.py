import numpy as np


class MatrixFactorization:
    def __init__(
        self,
        num_users,
        num_items,
        n_factors=20,
        lr=0.01,
        reg=0.02,
        n_epochs=10,
        seed=42,
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self._rng = np.random.default_rng(seed)
        self.user_factors = self._rng.normal(
            scale=0.1, size=(num_users, n_factors)
        ).astype(np.float32)
        self.item_factors = self._rng.normal(
            scale=0.1, size=(num_items, n_factors)
        ).astype(np.float32)
        self.user_bias = np.zeros(num_users, dtype=np.float32)
        self.item_bias = np.zeros(num_items, dtype=np.float32)
        self.global_mean = 0.0

    def fit(self, ratings_df):
        user_idx = ratings_df["user_idx"].to_numpy()
        item_idx = ratings_df["item_idx"].to_numpy()
        ratings = ratings_df["rating"].to_numpy(dtype=np.float32)
        self.global_mean = float(np.mean(ratings)) if len(ratings) else 0.0

        for _ in range(self.n_epochs):
            order = self._rng.permutation(len(ratings))
            for idx in order:
                u = user_idx[idx]
                i = item_idx[idx]
                r = ratings[idx]
                pred = (
                    self.global_mean
                    + self.user_bias[u]
                    + self.item_bias[i]
                    + np.dot(self.user_factors[u], self.item_factors[i])
                )
                err = r - pred

                self.user_bias[u] += self.lr * (err - self.reg * self.user_bias[u])
                self.item_bias[i] += self.lr * (err - self.reg * self.item_bias[i])
                self.user_factors[u] += self.lr * (
                    err * self.item_factors[i] - self.reg * self.user_factors[u]
                )
                self.item_factors[i] += self.lr * (
                    err * self.user_factors[u] - self.reg * self.item_factors[i]
                )
        return self

    def predict(self, user_idx, item_idx):
        return (
            self.global_mean
            + self.user_bias[user_idx]
            + self.item_bias[item_idx]
            + np.dot(self.user_factors[user_idx], self.item_factors[item_idx])
        )

    def full_prediction(self):
        return (
            self.global_mean
            + self.user_bias[:, None]
            + self.item_bias[None, :]
            + self.user_factors @ self.item_factors.T
        ).astype(np.float32)
