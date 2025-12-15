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

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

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


def build_models():
    models = [
        (
            "DecisionTree",
            lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
        ),
    ]

    if XGBClassifier is None:
        warnings.warn("xgboost 未安裝，略過 XGBClassifier。")
    else:
        models.append(
            (
                "XGBoost",
                lambda: XGBClassifier(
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
                ),
            )
        )

    if LGBMClassifier is None:
        warnings.warn("lightgbm 未安裝，略過 LGBMClassifier。")
    else:
        models.append(
            (
                "LightGBM",
                lambda: LGBMClassifier(
                    objective="binary",
                    boosting_type="gbdt",
                    num_leaves=31,
                    learning_rate=0.05,
                    n_estimators=300,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    min_child_samples=50,
                    reg_lambda=1.0,
                    random_state=RANDOM_STATE,
                ),
            )
        )

    if CatBoostClassifier is None:
        warnings.warn("catboost 未安裝，略過 CatBoostClassifier。")
    else:
        models.append(
            (
                "CatBoost",
                lambda: CatBoostClassifier(
                    depth=6,
                    learning_rate=0.05,
                    iterations=400,
                    l2_leaf_reg=3.0,
                    verbose=False,
                    random_seed=RANDOM_STATE,
                ),
            )
        )
    return models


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

    scores = {}
    for name, builder in build_models():
        print(f"\n=== Evaluating {name} ===")
        scores[name] = evaluate_timeseries(
            train_df, labels, order_series, builder, f"Engineered + {name}"
        )

    print("\n=== Summary (Engineered + TimeSeriesSplit, 5 folds) ===")
    for name, score in scores.items():
        print(f"{name}: F1={score:.4f}")

    best = max(scores.items(), key=lambda item: item[1]) if scores else None
    if best:
        print(f"\n最佳模型: {best[0]} (F1={best[1]:.4f})")
    else:
        print("沒有成功評估任何模型。")


if __name__ == "__main__":
    main()
