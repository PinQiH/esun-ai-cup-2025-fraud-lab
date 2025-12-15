import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from TransactionAlertClassifier import PreProcessing, TrainTestSplit


DEFAULT_DATA_DIR = "../dataset/40_初賽資料_V3 1/初賽資料"
DEFAULT_OUTPUT = "acct_transaction_cleaned.csv"
SAVE_TRANSFORMED = True


def load_datasets(dir_path):
    txn_path = os.path.join(dir_path, "acct_transaction.csv")
    alert_path = os.path.join(dir_path, "acct_alert.csv")
    predict_path = os.path.join(dir_path, "acct_predict.csv")
    df_txn = pd.read_csv(txn_path)
    df_alert = pd.read_csv(alert_path)
    df_predict = pd.read_csv(predict_path)
    return df_txn, df_alert, df_predict


def report_missing_values(df, name):
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print(f"[{name}] No missing values detected.")
        return
    print(f"[{name}] Missing values:")
    print(missing.sort_values(ascending=False))
    print()


def report_duplicate_accounts(df):
    subset_candidates = [
        ["from_acct", "to_acct", "txn_amt", "txn_time"],
        ["from_acct", "to_acct", "txn_amt", "txn_date"],
        ["from_acct", "to_acct", "txn_amt"],
    ]
    subset = next((cols for cols in subset_candidates if set(cols).issubset(df.columns)), None)
    if subset is None:
        subset = df.columns.tolist()
    dup_mask = df.duplicated(subset=subset, keep=False)
    dup_df = df[dup_mask].copy()
    if dup_df.empty:
        print("[acct_transaction] No duplicated transaction rows detected.")
        return dup_df
    print("[acct_transaction] Potential duplicate transactions:")
    group_col = "from_acct" if "from_acct" in dup_df.columns else subset[0]
    dup_counts = dup_df.groupby(group_col).size().sort_values(ascending=False)
    print(dup_counts.head(10))
    print("Rows flagged as duplicates:", len(dup_df))
    print()
    return dup_df


def detect_extreme_transactions(df, amt_col="txn_amt"):
    if amt_col not in df.columns:
        print(f"[acct_transaction] Column '{amt_col}' not found. Skip outlier detection.")
        return pd.DataFrame()
    q1, q3 = df[amt_col].quantile([0.25, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        print("[acct_transaction] IQR is zero. Transaction amounts lack variability.")
        return pd.DataFrame()
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    extremes = df[(df[amt_col] < lower) | (df[amt_col] > upper)].copy()
    if extremes.empty:
        print("[acct_transaction] No extreme transaction amounts detected via IQR rule.")
    else:
        print("[acct_transaction] Extreme transaction amounts detected:")
        print(f"Lower bound: {lower:.2f}, Upper bound: {upper:.2f}")
        print("Sample of extreme transactions:")
        print(extremes[[col for col in ["from_acct", "to_acct", amt_col] if col in extremes.columns]].head(10))
        print(f"Total extreme rows: {len(extremes)}")
    print()
    return extremes


def apply_amount_transforms(df, amt_col="txn_amt"):
    if amt_col not in df.columns:
        print(f"[acct_transaction] Column '{amt_col}' not found. Skip transforms.")
        return df
    transformed = df.copy()
    transformed[f"{amt_col}_log1p"] = np.log1p(transformed[amt_col])
    scaler = StandardScaler()
    transformed[f"{amt_col}_zscore"] = scaler.fit_transform(transformed[[amt_col]])
    print(f"[acct_transaction] Added '{amt_col}_log1p' and '{amt_col}_zscore' columns.")
    return transformed


def aggregate_transformed_features(df):
    target_cols = [col for col in ("txn_amt_log1p", "txn_amt_zscore") if col in df.columns]
    if not target_cols:
        print("[acct_transaction] No transformed columns available for aggregation.")
        return pd.DataFrame()

    def agg_direction(group_col, suffix):
        if group_col not in df.columns:
            return pd.DataFrame(columns=["acct"])
        agg = df.groupby(group_col)[target_cols].agg(["mean", "std"]).fillna(0)
        agg.columns = [f"{col}_{suffix}_{stat}" for col, stat in agg.columns]
        agg = agg.reset_index().rename(columns={group_col: "acct"})
        return agg

    send = agg_direction("from_acct", "send")
    recv = agg_direction("to_acct", "recv")
    if send.empty and recv.empty:
        return pd.DataFrame()
    features = pd.merge(send, recv, on="acct", how="outer").fillna(0)
    return features


def evaluate_f1(df_features, df_alert, df_test, label, test_size=0.2):
    X_train, _, y_train = TrainTestSplit(df_features, df_alert, df_test)
    feature_cols = X_train.drop(columns=["acct"])
    X_tr, X_val, y_tr, y_val = train_test_split(
        feature_cols,
        y_train,
        test_size=test_size,
        random_state=42,
        stratify=y_train,
    )
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_val)
    score = f1_score(y_val, y_pred)
    print(f"[F1] {label}: {score:.4f}")
    return score


def compare_f1_scores(df_txn_raw, df_txn_transformed, df_alert, df_predict):
    print("=== F1 Comparison (Baseline vs. Transformed) ===")
    base_features = PreProcessing(df_txn_raw)
    baseline_f1 = evaluate_f1(base_features, df_alert, df_predict, "Baseline (原始特徵)")

    extra_features = aggregate_transformed_features(df_txn_transformed)
    if extra_features.empty:
        print("[F1] 未偵測到額外特徵，轉換版 F1 與原始相同。")
        transformed_f1 = baseline_f1
    else:
        enhanced_features = base_features.merge(extra_features, on="acct", how="left").fillna(0)
        transformed_f1 = evaluate_f1(enhanced_features, df_alert, df_predict, "Transformed (含log/標準化)")
    print(f"[F1] Baseline: {baseline_f1:.4f}, Transformed: {transformed_f1:.4f}")


def main():
    df_txn, df_alert, df_predict = load_datasets(DEFAULT_DATA_DIR)
    print("=== Missing Value Report ===")
    report_missing_values(df_txn, "acct_transaction")
    report_missing_values(df_alert, "acct_alert")
    report_missing_values(df_predict, "acct_predict")

    print("=== Duplicate Transaction Check ===")
    report_duplicate_accounts(df_txn)

    print("=== Extreme Value Check ===")
    detect_extreme_transactions(df_txn)

    print("=== Normalization & Log Transform ===")
    df_txn_transformed = apply_amount_transforms(df_txn)

    if SAVE_TRANSFORMED:
        df_txn_transformed.to_csv(DEFAULT_OUTPUT, index=False)
        print(f"[acct_transaction] Transformed file saved to {DEFAULT_OUTPUT}")

    compare_f1_scores(df_txn, df_txn_transformed, df_alert, df_predict)


if __name__ == "__main__":
    main()
