import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
    warnings.warn("xgboost 未安裝，無法執行 XGBoost 模型。")

from FeatureEngineeringComparison import build_feature_dataframe, load_datasets
from TransactionAlertClassifier import PreProcessing, TrainTestSplit


DEFAULT_DATA_DIR = "../dataset/40_初賽資料_V3 1/初賽資料"
N_SPLITS = 5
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


def best_threshold(y_true, y_score, max_candidates=200):
    unique_scores = np.unique(y_score)
    if len(unique_scores) > max_candidates:
        thresholds = np.linspace(
            np.min(y_score),
            np.max(y_score),
            num=max_candidates,
            endpoint=True,
        )
    else:
        thresholds = unique_scores

    best_thr = 0.5
    best_f1 = -1.0
    for thr in thresholds:
        preds = (y_score >= thr).astype(int)
        score = f1_score(y_true, preds)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr, best_f1


def evaluate_timeseries_with_threshold(X_df, y_series, order_series, model_builder, label):
    features = X_df.drop(columns=["acct"]).to_numpy()
    labels = y_series.to_numpy()
    order_vals = normalize_order(order_series)
    sorted_idx = np.argsort(order_vals)
    features = features[sorted_idx]
    labels = labels[sorted_idx]

    splitter = TimeSeriesSplit(n_splits=N_SPLITS)
    default_scores = []
    best_scores = []
    best_thresholds = []

    for fold, (train_idx, val_idx) in enumerate(splitter.split(features), start=1):
        X_tr, X_val = features[train_idx], features[val_idx]
        y_tr, y_val = labels[train_idx], labels[val_idx]

        model = model_builder()
        model.fit(X_tr, y_tr)

        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_val)[:, 1]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_val)
            y_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        else:
            y_proba = model.predict(X_val).astype(float)

        default_pred = (y_proba >= 0.5).astype(int)
        default_f1 = f1_score(y_val, default_pred)

        thr, tuned_f1 = best_threshold(y_val, y_proba)
        tuned_pred = (y_proba >= thr).astype(int)
        tuned_f1_checked = f1_score(y_val, tuned_pred)

        default_scores.append(default_f1)
        best_scores.append(tuned_f1_checked)
        best_thresholds.append(thr)

        print(
            f"[Fold {fold}] {label} default_F1={default_f1:.4f}, "
            f"best_thr={thr:.3f}, tuned_F1={tuned_f1_checked:.4f}"
        )

    default_mean = float(np.mean(default_scores)) if default_scores else 0.0
    tuned_mean = float(np.mean(best_scores)) if best_scores else 0.0
    avg_thr = float(np.mean(best_thresholds)) if best_thresholds else 0.5

    print(
        f"[F1-timeseries] {label}: default_mean={default_mean:.4f}, "
        f"tuned_mean={tuned_mean:.4f}, avg_best_thr={avg_thr:.3f}"
    )
    return default_mean, tuned_mean, avg_thr


def build_xgboost_builder():
    if XGBClassifier is None:
        raise RuntimeError("xgboost 未安裝，無法執行此腳本。")
    return lambda: XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_estimators=200,
        random_state=RANDOM_STATE,
        use_label_encoder=False,
    )


def build_decision_tree_builder():
    return lambda: DecisionTreeClassifier(random_state=RANDOM_STATE)


def main():
    if XGBClassifier is None:
        raise SystemExit("請先安裝 xgboost 再執行此腳本。")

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

    print("=== DecisionTree baseline with threshold sweep ===")
    evaluate_timeseries_with_threshold(
        train_df,
        labels,
        order_series,
        build_decision_tree_builder(),
        "DecisionTree",
    )

    print("\n=== XGBoost with threshold sweep ===")
    xgb_default, xgb_tuned, _ = evaluate_timeseries_with_threshold(
        train_df,
        labels,
        order_series,
        build_xgboost_builder(),
        "XGBoost",
    )

    print(
        f"\n[F1 Summary] DecisionTree tuned mean already displayed. "
        f"XGBoost default_mean={xgb_default:.4f}, tuned_mean={xgb_tuned:.4f}"
    )


if __name__ == "__main__":
    main()
