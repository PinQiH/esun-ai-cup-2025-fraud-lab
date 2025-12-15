import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

from FeatureEngineeringComparison import build_feature_dataframe, load_datasets
from TransactionAlertClassifier import PreProcessing, TrainTestSplit


DEFAULT_DATA_DIR = "../dataset/40_初賽資料_V3 1/初賽資料"
N_SPLITS = 5
LOW_RATIO_THRESHOLD = 0.15


def compute_account_day_order(df_txn):
    if "txn_date" not in df_txn.columns:
        return {}
    send = df_txn[["from_acct", "txn_date"]].rename(columns={"from_acct": "acct"})
    recv = df_txn[["to_acct", "txn_date"]].rename(columns={"to_acct": "acct"})
    all_rows = pd.concat([send, recv], ignore_index=True)
    all_rows["txn_date"] = pd.to_numeric(all_rows["txn_date"], errors="coerce")
    order_map = all_rows.groupby("acct")["txn_date"].min().to_dict()
    return order_map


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


def baseline_model():
    return DecisionTreeClassifier(random_state=42)


def balanced_class_weight_model():
    return DecisionTreeClassifier(random_state=42, class_weight="balanced")


def smote_model():
    sampler = SMOTE(random_state=42)
    clf = DecisionTreeClassifier(random_state=42)
    return Pipeline([("smote", sampler), ("clf", clf)])


def hybrid_sampler_model():
    return Pipeline(
        [
            ("smote", SMOTE(random_state=42)),
            ("under", RandomUnderSampler(random_state=42)),
            ("clf", DecisionTreeClassifier(random_state=42)),
        ]
    )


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

    pos_ratio = labels.mean()
    print(f"Positive ratio (警示帳戶比例): {pos_ratio:.4f}")

    scores = {}
    scores["baseline"] = evaluate_timeseries(
        train_df,
        labels,
        order_series,
        baseline_model,
        "Engineered (無平衡)",
    )

    strategies = []
    if pos_ratio < LOW_RATIO_THRESHOLD:
        strategies = [
            ("class_weight", balanced_class_weight_model),
            ("smote", smote_model),
            ("smote+under", hybrid_sampler_model),
        ]
        print(
            f"Ratio < {LOW_RATIO_THRESHOLD}, 啟用平衡策略以降低偏向。"
        )
    else:
        print(
            f"Ratio >= {LOW_RATIO_THRESHOLD}, 僅回報 baseline F1。"
        )

    for name, builder in strategies:
        scores[name] = evaluate_timeseries(
            train_df,
            labels,
            order_series,
            builder,
            f"Engineered ({name})",
        )

    if len(scores) > 1:
        best_strategy = max(scores, key=scores.get)
        print(
            f"最佳策略: {best_strategy}，F1={scores[best_strategy]:.4f} (baseline={scores['baseline']:.4f})"
        )
    else:
        print("沒有觸發平衡策略，baseline F1 即為結果。")


if __name__ == "__main__":
    main()
