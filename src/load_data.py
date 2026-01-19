import numpy as np
import pandas as pd


def load_ratings_csv(
    path,
    max_rows=None,
    min_user_ratings=5,
    min_item_ratings=5,
):
    df = pd.read_csv(path, usecols=["userId", "movieId", "rating"], nrows=max_rows)
    if min_user_ratings is not None and min_user_ratings > 1:
        user_counts = df["userId"].value_counts()
        df = df[df["userId"].isin(user_counts[user_counts >= min_user_ratings].index)]
    if min_item_ratings is not None and min_item_ratings > 1:
        item_counts = df["movieId"].value_counts()
        df = df[df["movieId"].isin(item_counts[item_counts >= min_item_ratings].index)]
    return df.reset_index(drop=True)


def filter_top_users_items(df, max_users=None, max_items=None):
    if max_users is not None:
        top_users = df["userId"].value_counts().nlargest(max_users).index
        df = df[df["userId"].isin(top_users)]
    if max_items is not None:
        top_items = df["movieId"].value_counts().nlargest(max_items).index
        df = df[df["movieId"].isin(top_items)]
    return df.reset_index(drop=True)


def remap_user_item_ids(df):
    user_ids = df["userId"].unique()
    item_ids = df["movieId"].unique()
    user_map = {user_id: idx for idx, user_id in enumerate(user_ids)}
    item_map = {item_id: idx for idx, item_id in enumerate(item_ids)}
    df = df.copy()
    df["user_idx"] = df["userId"].map(user_map).astype(np.int32)
    df["item_idx"] = df["movieId"].map(item_map).astype(np.int32)
    return df, user_map, item_map


def build_rating_matrix(df, num_users, num_items):
    matrix = np.zeros((num_users, num_items), dtype=np.float32)
    matrix[df["user_idx"].to_numpy(), df["item_idx"].to_numpy()] = df[
        "rating"
    ].to_numpy(dtype=np.float32)
    return matrix


def train_test_split_by_user(df, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []
    for _, group in df.groupby("user_idx"):
        indices = group.index.to_numpy()
        if len(indices) < 2:
            train_indices.extend(indices.tolist())
            continue
        n_test = max(1, int(len(indices) * test_ratio))
        n_test = min(n_test, len(indices) - 1)
        test_idx = rng.choice(indices, size=n_test, replace=False)
        test_indices.extend(test_idx.tolist())
        train_mask = np.ones(len(indices), dtype=bool)
        train_mask[np.isin(indices, test_idx)] = False
        train_indices.extend(indices[train_mask].tolist())
    train_df = df.loc[train_indices].reset_index(drop=True)
    test_df = df.loc[test_indices].reset_index(drop=True)
    return train_df, test_df
