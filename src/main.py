import argparse
import os
import sys

import numpy as np
import pandas as pd

from collaborative import predict_item_based, predict_user_based
from evaluation import precision_recall_at_k, rmse, rmse_from_model
from load_data import (
    build_rating_matrix,
    filter_top_users_items,
    load_ratings_csv,
    remap_user_item_ids,
    train_test_split_by_user,
)
from matrix_factorization import MatrixFactorization


def run_evaluation(name, predictions, train_matrix, test_df, top_k):
    model_rmse = rmse(predictions, test_df)
    precision, recall = precision_recall_at_k(
        predictions, train_matrix, test_df, k=top_k
    )
    print(
        f"{name}: RMSE={model_rmse:.4f} | Precision@{top_k}={precision:.4f} | "
        f"Recall@{top_k}={recall:.4f}"
    )


MODEL_ALIASES = {
    "all": "all",
    "user": "user",
    "user-based": "user",
    "item": "item",
    "item-based": "item",
    "iten": "item",
    "iten-based": "item",
    "mf": "mf",
    "matrix-factorization": "mf",
}
MAX_DENSE_ELEMENTS = 50_000_000


def parse_model(value):
    key = value.lower()
    if key not in MODEL_ALIASES:
        raise argparse.ArgumentTypeError(
            "Model must be one of: all, user, item, mf (also accepts user-based/item-based)."
        )
    return MODEL_ALIASES[key]


def prompt_model(default_model):
    options = {
        "1": "user",
        "2": "item",
        "3": "mf",
        "4": "all",
    }
    print("Model (rodzaj algorytmu): 1) user-based 2) item-based 3) mf 4) all")
    while True:
        raw = input(f"Wybierz model (numer lub nazwa) [{default_model}]: ").strip().lower()
        if raw == "":
            return default_model
        if raw in options:
            return options[raw]
        try:
            return parse_model(raw)
        except argparse.ArgumentTypeError:
            print("Niepoprawny model. Wpisz 1-4 lub nazwe modelu.")


def prompt_int(label, default=None, min_value=None):
    default_text = "" if default is None else str(default)
    while True:
        raw = input(f"{label} [{default_text}]: ").strip()
        if raw == "":
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Podaj liczbe calkowita.")
            continue
        if min_value is not None and value < min_value:
            print(f"Wartosc musi byc >= {min_value}.")
            continue
        return value


def run_interactive_menu(args):
    print("Menu: Enter = domyslne ustawienie.")
    args.model = prompt_model(args.model)
    args.max_rows = prompt_int(
        "Max rows (limit wierszy z ratings.csv; 0=all)", args.max_rows, min_value=0
    )
    args.min_user_ratings = prompt_int(
        "Min user ratings (min. ocen na uzytkownika; 0=all)",
        args.min_user_ratings,
        min_value=0,
    )
    args.min_item_ratings = prompt_int(
        "Min item ratings (min. ocen na item; 0=all)",
        args.min_item_ratings,
        min_value=0,
    )
    args.max_users = prompt_int(
        "Max users (limit liczby uzytkownikow; 0=all)", args.max_users, min_value=0
    )
    args.max_items = prompt_int(
        "Max items (limit liczby itemow; 0=all)", args.max_items, min_value=0
    )
    if args.model in ("user", "all"):
        args.user_k = prompt_int(
            "User-based K (liczba sasiadow)", args.user_k, min_value=1
        )
    if args.model in ("item", "all"):
        args.item_k = prompt_int(
            "Item-based K (liczba sasiadow)", args.item_k, min_value=1
        )
    args.user_id = prompt_int(
        "UserId (ID z ratings.csv; puste=skip)", args.user_id, min_value=0
    )
    if args.user_id is not None:
        args.recommendations = prompt_int(
            "Top-N rekomendacji (ile wyswietlic)", args.recommendations, min_value=1
        )
    return args


def top_recommendations(predictions, train_matrix, user_idx, top_n):
    scores = predictions[user_idx].copy()
    rated_mask = train_matrix[user_idx] > 0
    scores[rated_mask] = -np.inf
    available = scores.size - int(rated_mask.sum())
    if available <= 0:
        return []
    top_n = min(top_n, available)
    top_idx = np.argpartition(scores, -top_n)[-top_n:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    return [(idx, float(scores[idx])) for idx in top_idx]


def top_recommendations_from_mf(model, user_idx, rated_items, top_n):
    scores = (
        model.global_mean
        + model.user_bias[user_idx]
        + model.item_bias
        + model.item_factors @ model.user_factors[user_idx]
    ).astype(np.float32)
    if rated_items:
        scores[list(rated_items)] = -np.inf
    available = scores.size - (len(rated_items) if rated_items else 0)
    if available <= 0:
        return []
    top_n = min(top_n, available)
    top_idx = np.argpartition(scores, -top_n)[-top_n:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    return [(idx, float(scores[idx])) for idx in top_idx]


def load_movie_titles(path):
    if not path or not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path, usecols=["movieId", "title"])
    except Exception:
        return {}
    return dict(zip(df["movieId"].to_numpy(), df["title"].to_numpy()))


def build_user_rated_items(train_df, num_users):
    rated_items = [set() for _ in range(num_users)]
    for row in train_df.itertuples(index=False):
        rated_items[row.user_idx].add(row.item_idx)
    return rated_items


def show_recommendations(
    user_id,
    predictions_by_model,
    mf_model,
    train_matrix,
    user_rated_items,
    user_map,
    item_map,
    model_labels,
    model_choice,
    movie_titles,
    top_n,
):
    user_idx = user_map[user_id]
    models_to_show = (
        list(predictions_by_model.keys())
        if model_choice == "all"
        else [model_choice]
    )
    for model_key in models_to_show:
        if model_key not in predictions_by_model:
            print(f"{model_labels[model_key]}: no predictions available.")
            continue
        header_suffix = f" ({model_labels[model_key]})" if len(models_to_show) > 1 else ""
        if model_key == "mf" and predictions_by_model[model_key] is None:
            if mf_model is None:
                print(f"{model_labels[model_key]}: no predictions available.")
                continue
            rated_items = (
                user_rated_items[user_idx] if user_rated_items is not None else set()
            )
            recs = top_recommendations_from_mf(mf_model, user_idx, rated_items, top_n)
        else:
            recs = top_recommendations(
                predictions_by_model[model_key],
                train_matrix,
                user_idx,
                top_n,
            )
        print(f"Top-{top_n} rekomendacji dla uzytkownika {user_id}{header_suffix}:")
        if not recs:
            print("  (no available items)")
            continue
        for rank, (item_idx, score) in enumerate(recs, start=1):
            item_id = item_map[item_idx]
            title = movie_titles.get(item_id)
            if title:
                print(f"  {rank}. {title}")
            else:
                print(f"  {rank}. item={item_id} score={score:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Simple recommendation system demo.")
    parser.add_argument(
        "--ratings-path",
        default="data/movies/ratings.csv",
        help="Path to ratings CSV.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=200000,
        help="Limit rows; <=0 to load all.",
    )
    parser.add_argument("--min-user-ratings", type=int, default=5)
    parser.add_argument("--min-item-ratings", type=int, default=5)
    parser.add_argument("--max-users", type=int, default=2000)
    parser.add_argument("--max-items", type=int, default=1000)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--user-k", type=int, default=20)
    parser.add_argument("--item-k", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--mf-factors", type=int, default=20)
    parser.add_argument("--mf-epochs", type=int, default=10)
    parser.add_argument("--mf-lr", type=float, default=0.01)
    parser.add_argument("--mf-reg", type=float, default=0.02)
    parser.add_argument(
        "--movies-path",
        default="data/movies/movies.csv",
        help="Path to movies CSV with titles.",
    )
    parser.add_argument(
        "--model",
        type=parse_model,
        default="user",
        help="Model: all, user, item, mf (accepts user-based/item-based).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run interactive menu in the terminal.",
    )
    parser.add_argument(
        "--user-id",
        type=int,
        default=None,
        help="Original userId from ratings.csv for recommendations.",
    )
    parser.add_argument(
        "--recommendations",
        type=int,
        default=10,
        help="Number of recommendations to display for a user.",
    )
    args = parser.parse_args()
    interactive_mode = args.interactive or (len(sys.argv) == 1 and sys.stdin.isatty())
    if interactive_mode:
        args = run_interactive_menu(args)

    if args.max_rows is not None and args.max_rows <= 0:
        args.max_rows = None
    if args.max_users is not None and args.max_users <= 0:
        args.max_users = None
    if args.max_items is not None and args.max_items <= 0:
        args.max_items = None

    ratings = load_ratings_csv(
        args.ratings_path,
        max_rows=args.max_rows,
        min_user_ratings=args.min_user_ratings,
        min_item_ratings=args.min_item_ratings,
    )
    ratings = filter_top_users_items(
        ratings, max_users=args.max_users, max_items=args.max_items
    )
    ratings, user_map, item_map = remap_user_item_ids(ratings)
    num_users = len(user_map)
    num_items = len(item_map)
    if num_users == 0 or num_items == 0:
        raise SystemExit("No data after filtering. Adjust limits and try again.")

    train_df, test_df = train_test_split_by_user(
        ratings, test_ratio=args.test_ratio, seed=args.seed
    )
    dense_possible = num_users * num_items <= MAX_DENSE_ELEMENTS
    train_matrix = (
        build_rating_matrix(train_df, num_users, num_items) if dense_possible else None
    )
    needs_recommendations = args.user_id is not None or sys.stdin.isatty()
    user_rated_items = None
    if train_matrix is None and needs_recommendations:
        user_rated_items = build_user_rated_items(train_df, num_users)

    print(
        f"Users: {num_users} | Items: {num_items} | "
        f"Train ratings: {len(train_df)} | Test ratings: {len(test_df)}"
    )

    model_labels = {"user": "User-based", "item": "Item-based", "mf": "Matrix factorization"}
    predictions_by_model = {}

    if args.model in ("all", "user"):
        if train_matrix is None:
            print("User-based: skipped (dataset too large for dense matrix).")
        else:
            user_predictions = predict_user_based(train_matrix, k=args.user_k)
            predictions_by_model["user"] = user_predictions
            run_evaluation(
                "User-based", user_predictions, train_matrix, test_df, args.top_k
            )

    if args.model in ("all", "item"):
        item_matrix_size = num_items * num_items
        if train_matrix is None or item_matrix_size > MAX_DENSE_ELEMENTS:
            print("Item-based: skipped (too many items for dense similarity).")
        else:
            item_predictions = predict_item_based(train_matrix, k=args.item_k)
            predictions_by_model["item"] = item_predictions
            run_evaluation(
                "Item-based", item_predictions, train_matrix, test_df, args.top_k
            )

    mf_model = None
    if args.model in ("all", "mf"):
        mf_model = MatrixFactorization(
            num_users,
            num_items,
            n_factors=args.mf_factors,
            lr=args.mf_lr,
            reg=args.mf_reg,
            n_epochs=args.mf_epochs,
            seed=args.seed,
        ).fit(train_df)
        if train_matrix is not None:
            mf_predictions = mf_model.full_prediction()
            predictions_by_model["mf"] = mf_predictions
            run_evaluation(
                "Matrix factorization",
                mf_predictions,
                train_matrix,
                test_df,
                args.top_k,
            )
        else:
            mf_rmse = rmse_from_model(mf_model, test_df)
            print(
                f"Matrix factorization: RMSE={mf_rmse:.4f} | "
                "Precision/Recall skipped (dataset too large)."
            )
            predictions_by_model["mf"] = None

    movie_titles = load_movie_titles(args.movies_path)
    reverse_item_map = {idx: item_id for item_id, idx in item_map.items()}
    if args.user_id is not None:
        if args.user_id not in user_map:
            raise SystemExit(
                "User id not found after filtering. Try a different user or adjust limits."
            )
        show_recommendations(
            args.user_id,
            predictions_by_model,
            mf_model,
            train_matrix,
            user_rated_items,
            user_map,
            reverse_item_map,
            model_labels,
            args.model,
            movie_titles,
            args.recommendations,
        )
    elif sys.stdin.isatty():
        while True:
            try:
                raw = input("Podaj userId (opcjonalnie topN, puste = koniec): ").strip()
            except EOFError:
                break
            if raw == "":
                break
            parts = raw.split()
            if len(parts) not in (1, 2):
                print("Podaj: userId lub userId topN.")
                continue
            try:
                user_id = int(parts[0])
            except ValueError:
                print("Podaj liczbe calkowita userId.")
                continue
            top_n = args.recommendations
            if len(parts) == 2:
                try:
                    top_n = int(parts[1])
                except ValueError:
                    print("Podaj liczbe calkowita topN.")
                    continue
                if top_n <= 0:
                    print("topN musi byc dodatnie.")
                    continue
            if user_id not in user_map:
                print(
                    "User id not found after filtering. Try a different user or adjust limits."
                )
                continue
            show_recommendations(
                user_id,
                predictions_by_model,
                mf_model,
                train_matrix,
                user_rated_items,
                user_map,
                reverse_item_map,
                model_labels,
                args.model,
                movie_titles,
                top_n,
            )


if __name__ == "__main__":
    main()
