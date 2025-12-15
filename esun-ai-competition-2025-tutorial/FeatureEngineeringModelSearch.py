import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

from FeatureEngineeringComparison import build_feature_dataframe, load_datasets
from TransactionAlertClassifier import PreProcessing, TrainTestSplit


DEFAULT_DATA_DIR = "../dataset/40_初賽資料_V3 1/初賽資料"
N_SPLITS = 5
N_RANDOM_RF = 5
N_RANDOM_GB = 5
RANDOM_STATE = 42


def compute_account_day_order(df_txn):
    if "txn_date" not in df_txn.columns:
        return {}
    send = df_txn[["from_acct", "txn_date"]].rename(columns={"from_acct": "acct"})
    recv = df_txn[["to_acct", "txn_date"]].rename(columns={"to_acct": "acct"})
    all_rows = pd.concat([send, recv], ignore_index=True)
    all_rows["txn_date"] = pd.to_numeric(all_rows["txn_date"], errors="coerce")
    return all_rows.groupby("acct")["txn_date"].min().to_dict()


def prepare_train_data(feature_df, df_alert, df_predict):
    X_train, _, y_train = TrainTestSplit(feature_df, df_alert, df_predict)
    return X_train, y_train, X_train["acct"]


def normalize_order(order_series):
    order_vals = order_series.to_numpy(dtype=float)
    if np.isnan(order_vals).all():
        order_vals = np.arange(len(order_vals), dtype=float)
    else:
        max_val = np.nanmax(order_vals[np.isfinite(order_vals)])
        order_vals = np.where(np.isnan(order_vals), max_val + 1, order_vals)
    return order_vals


def evaluate_timeseries(X_df, y_series, order_series, model_builder, label):
    features = X_df.drop(columns=["acct"]).to_numpy()
    labels = y_series.to_numpy()
    order_vals = normalize_order(order_series)
    sorted_idx = np.argsort(order_vals)
    features = features[sorted_idx]
    labels = labels[sorted_idx]

    splitter = TimeSeriesSplit(n_splits=N_SPLITS)
    scores = []
    for train_idx, val_idx in splitter.split(features):
        X_tr, X_val = features[train_idx], features[val_idx]
        y_tr, y_val = labels[train_idx], labels[val_idx]
        model = model_builder()
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        scores.append(f1_score(y_val, y_pred))

    mean_score = float(np.mean(scores)) if scores else 0.0
    print(f"[F1-timeseries] {label}: mean={mean_score:.4f}, folds={scores}")
    return mean_score


def random_search(model_class, param_grid, n_iter, features, labels, order_series, label_prefix):
    rng = np.random.default_rng(RANDOM_STATE)
    candidates = []
    for params in param_grid:
        candidates.append(params)
    if not candidates:
        return 0.0, None

    sampled = []
    for _ in range(min(n_iter, len(candidates))):
        sampled.append(candidates[rng.integers(len(candidates))])

    best_score = -np.inf
    best_params = None
    for params in sampled:
        def builder():
            return model_class(**params, random_state=RANDOM_STATE) if "random_state" in model_class().get_params() else model_class(**params)

        score = evaluate_timeseries(features, labels, order_series, builder, f"{label_prefix} {params}")
        if score > best_score:
            best_score = score
            best_params = params
    print(f"[Search] {label_prefix} best params: {best_params}, F1={best_score:.4f}")
    return best_score, best_params


def hist_gb_builder(params):
    def builder():
        return HistGradientBoostingClassifier(
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", None),
            max_leaf_nodes=params.get("max_leaf_nodes", 31),
            min_samples_leaf=params.get("min_samples_leaf", 20),
            l2_regularization=params.get("l2_regularization", 0.0),
            random_state=RANDOM_STATE,
        )
    return builder


def hist_gb_search(features, labels, order_series):
    param_grid = [
        {"learning_rate": lr, "max_depth": depth, "min_samples_leaf": leaf}
        for lr in [0.05, 0.1, 0.2]
        for depth in [None, 3, 5]
        for leaf in [10, 20, 40]
    ]
    rng = np.random.default_rng(RANDOM_STATE)
    sampled = rng.choice(len(param_grid), size=min(N_RANDOM_GB, len(param_grid)), replace=False)

    best_score = -np.inf
    best_params = None
    for idx in sampled:
        params = param_grid[idx]
        score = evaluate_timeseries(
            features,
            labels,
            order_series,
            hist_gb_builder(params),
            f"HistGB {params}",
        )
        if score > best_score:
            best_score = score
            best_params = params
    print(f"[Search] HistGB best params: {best_params}, F1={best_score:.4f}")
    return best_score, best_params


def random_forest_search(features, labels, order_series):
    param_grid = [
        {
            "n_estimators": n,
            "max_depth": d,
            "min_samples_leaf": leaf,
            "max_features": mf,
        }
        for n in [200, 400, 600]
        for d in [None, 8, 12]
        for leaf in [1, 5, 10]
        for mf in ["sqrt", "log2", 0.5]
    ]
    rng = np.random.default_rng(RANDOM_STATE)
    sampled = rng.choice(len(param_grid), size=min(N_RANDOM_RF, len(param_grid)), replace=False)

    best_score = -np.inf
    best_params = None
    for idx in sampled:
        params = param_grid[idx]

        def builder():
            return RandomForestClassifier(
                **params,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )

        score = evaluate_timeseries(
            features,
            labels,
            order_series,
            builder,
            f"RandomForest {params}",
        )
        if score > best_score:
            best_score = score
            best_params = params
    print(f"[Search] RandomForest best params: {best_params}, F1={best_score:.4f}")
    return best_score, best_params


def main():
    df_txn, df_alert, df_predict = load_datasets(DEFAULT_DATA_DIR)
    base_features = PreProcessing(df_txn)
    engineered_features = base_features.merge(
        build_feature_dataframe(df_txn), on="acct", how="left"
    ).fillna(0)

    train_df, labels, acct_series = prepare_train_data(
        engineered_features, df_alert, df_predict
    )
    order_map = compute_account_day_order(df_txn)
    order_series = acct_series.map(order_map)

    print("=== Baseline DecisionTree (Engineered + TimeSeriesSplit) ===")
    baseline_score = evaluate_timeseries(
        train_df,
        labels,
        order_series,
        lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Baseline DT",
    )

    print("\n=== RandomForest Random Search ===")
    rf_score, rf_params = random_forest_search(train_df, labels, order_series)

    print("\n=== HistGradientBoosting (Gradient Boosting) Random Search ===")
    gb_score, gb_params = hist_gb_search(train_df, labels, order_series)

    print(
        f"\n[F1 Summary] Baseline={baseline_score:.4f}, "
        f"Best RandomForest={rf_score:.4f} ({rf_params}), "
        f"Best HistGB={gb_score:.4f} ({gb_params})"
    )


if __name__ == "__main__":
    main()
