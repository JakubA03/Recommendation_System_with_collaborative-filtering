import numpy as np


def rmse(predictions, test_df):
    preds = predictions[
        test_df["user_idx"].to_numpy(), test_df["item_idx"].to_numpy()
    ].astype(np.float32)
    errors = test_df["rating"].to_numpy(dtype=np.float32) - preds
    return float(np.sqrt(np.mean(errors**2)))


def rmse_from_model(model, test_df):
    user_idx = test_df["user_idx"].to_numpy()
    item_idx = test_df["item_idx"].to_numpy()
    ratings = test_df["rating"].to_numpy(dtype=np.float32)
    preds = (
        model.global_mean
        + model.user_bias[user_idx]
        + model.item_bias[item_idx]
        + np.sum(model.user_factors[user_idx] * model.item_factors[item_idx], axis=1)
    ).astype(np.float32)
    errors = ratings - preds
    return float(np.sqrt(np.mean(errors**2)))


def precision_recall_at_k(predictions, train_matrix, test_df, k=10, threshold=4.0):
    num_users, num_items = train_matrix.shape
    rated_mask = train_matrix > 0

    user_test_items = {}
    for row in test_df.itertuples(index=False):
        if row.rating >= threshold:
            user_test_items.setdefault(row.user_idx, set()).add(row.item_idx)

    precisions = []
    recalls = []
    for user_idx, relevant_items in user_test_items.items():
        scores = predictions[user_idx].copy()
        scores[rated_mask[user_idx]] = -np.inf
        available = num_items - int(rated_mask[user_idx].sum())
        if available <= 0:
            continue
        k_eff = min(k, available)
        top_items = np.argpartition(scores, -k_eff)[-k_eff:]
        top_items = top_items[np.argsort(scores[top_items])[::-1]]
        hits = len(set(top_items.tolist()) & relevant_items)
        precisions.append(hits / k_eff)
        recalls.append(hits / len(relevant_items))

    precision = float(np.mean(precisions)) if precisions else 0.0
    recall = float(np.mean(recalls)) if recalls else 0.0
    return precision, recall
