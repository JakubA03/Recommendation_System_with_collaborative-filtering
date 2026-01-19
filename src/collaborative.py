import numpy as np


def _masked_mean(matrix, axis):
    mask = matrix > 0
    counts = mask.sum(axis=axis)
    sums = matrix.sum(axis=axis)
    means = np.divide(
        sums,
        counts,
        out=np.zeros_like(sums, dtype=np.float32),
        where=counts > 0,
    )
    return means.astype(np.float32)


def _cosine_similarity(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = matrix / norms
    return normalized @ normalized.T


def _keep_top_k(similarity, k):
    if k is None or k >= similarity.shape[1]:
        return similarity
    k = max(1, k)
    abs_sim = np.abs(similarity)
    topk_idx = np.argpartition(-abs_sim, kth=k - 1, axis=1)[:, :k]
    mask = np.zeros_like(similarity, dtype=bool)
    rows = np.arange(similarity.shape[0])[:, None]
    mask[rows, topk_idx] = True
    return np.where(mask, similarity, 0.0)


def predict_user_based(rating_matrix, k=20):
    user_means = _masked_mean(rating_matrix, axis=1)
    centered = rating_matrix - user_means[:, None]
    centered[rating_matrix == 0] = 0.0
    similarity = _cosine_similarity(centered)
    np.fill_diagonal(similarity, 0.0)
    similarity = _keep_top_k(similarity, k)

    num_users = rating_matrix.shape[0]
    predictions = np.zeros_like(rating_matrix, dtype=np.float32)
    for user_idx in range(num_users):
        weights = similarity[user_idx]
        denom = np.sum(np.abs(weights))
        if denom == 0:
            predictions[user_idx] = user_means[user_idx]
            continue
        weighted_sum = weights @ centered
        predictions[user_idx] = user_means[user_idx] + weighted_sum / (denom + 1e-8)
    return predictions


def predict_item_based(rating_matrix, k=40):
    item_means = _masked_mean(rating_matrix, axis=0)
    centered = rating_matrix - item_means[None, :]
    centered[rating_matrix == 0] = 0.0
    similarity = _cosine_similarity(centered.T)
    np.fill_diagonal(similarity, 0.0)
    similarity = _keep_top_k(similarity, k)

    numerator = centered @ similarity
    rated_mask = (rating_matrix > 0).astype(np.float32)
    denominator = rated_mask @ np.abs(similarity)
    predictions = item_means[None, :] + numerator / (denominator + 1e-8)
    return predictions.astype(np.float32)
