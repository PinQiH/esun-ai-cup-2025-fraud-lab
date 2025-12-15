import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

from FeatureEngineeringComparison import build_feature_dataframe, load_datasets
from TransactionAlertClassifier import PreProcessing, TrainTestSplit


DEFAULT_DATA_DIR = "../dataset/40_初賽資料_V3 1/初賽資料"
N_SPLITS = 5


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
    order = X_train["acct"]
    return X_train, y_train, order


def time_series_split(features, labels, order_values):
    order_vals = order_values.fillna(order_values.max() + 1).to_numpy()
    sorted_idx = np.argsort(order_vals)
    features_sorted = features[sorted_idx]
    labels_sorted = labels[sorted_idx]
    splitter = TimeSeriesSplit(n_splits=N_SPLITS)
    return splitter.split(features_sorted), features_sorted, labels_sorted


def kfold_split(features, labels):
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    return splitter.split(features, labels), features, labels


def evaluate_cv(X_df, y_series, order_series, label, mode):
    features = X_df.drop(columns=["acct"]).to_numpy()
    labels = y_series.to_numpy()

    if mode == "timeseries":
        splitter, feat, lab = time_series_split(features, labels, order_series)
    else:
        splitter, feat, lab = kfold_split(features, labels)

    scores = []
    for train_idx, val_idx in splitter:
        X_tr, X_val = feat[train_idx], feat[val_idx]
        y_tr, y_val = lab[train_idx], lab[val_idx]
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        score = f1_score(y_val, y_pred)
        scores.append(score)

    mean_score = float(np.mean(scores)) if scores else 0.0
    print(f"[F1-{mode}] {label}: mean={mean_score:.4f}, folds={scores}")
    return mean_score


def main():
    df_txn, df_alert, df_predict = load_datasets(DEFAULT_DATA_DIR)
    order_map = compute_account_day_order(df_txn)

    base_features = PreProcessing(df_txn)
    engineered_features = base_features.merge(
        build_feature_dataframe(df_txn),
        on="acct",
        how="left",
    ).fillna(0)

    base_train, y_train, acct_series = prepare_train_data(base_features, df_alert, df_predict)
    engineered_train, y_train_eng, acct_series_eng = prepare_train_data(
        engineered_features, df_alert, df_predict
    )

    base_orders = acct_series.map(order_map)
    eng_orders = acct_series_eng.map(order_map)

    for mode in ("kfold", "timeseries"):
        print(f"=== CV mode: {mode}, splits: {N_SPLITS} ===")
        base_score = evaluate_cv(
            base_train,
            y_train,
            base_orders,
            "Baseline (原始特徵)",
            mode,
        )
        eng_score = evaluate_cv(
            engineered_train,
            y_train_eng,
            eng_orders,
            "Engineered (新增特徵)",
            mode,
        )
        print(f"[F1-{mode}] Baseline={base_score:.4f}, Engineered={eng_score:.4f}")


if __name__ == "__main__":
    main()
