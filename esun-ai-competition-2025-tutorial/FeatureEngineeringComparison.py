import os
from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from TransactionAlertClassifier import PreProcessing, TrainTestSplit


DEFAULT_DATA_DIR = "../dataset/40_初賽資料_V3 1/初賽資料"


def load_datasets(dir_path):
    txn_path = os.path.join(dir_path, "acct_transaction.csv")
    alert_path = os.path.join(dir_path, "acct_alert.csv")
    predict_path = os.path.join(dir_path, "acct_predict.csv")
    df_txn = pd.read_csv(txn_path)
    df_alert = pd.read_csv(alert_path)
    df_predict = pd.read_csv(predict_path)
    return df_txn, df_alert, df_predict


def add_time_columns(df):
    if "txn_time" in df.columns:
        time_series = pd.to_datetime(
            df["txn_time"].astype(str),
            format="%H:%M:%S",
            errors="coerce",
        )
        hour_series = time_series.dt.hour
    else:
        hour_series = pd.Series(np.nan, index=df.index)

    if "txn_date" in df.columns:
        day_index = pd.to_numeric(df["txn_date"], errors="coerce")
        weekday_series = ((day_index - 1) % 7).astype(float)
    else:
        weekday_series = pd.Series(np.nan, index=df.index)

    return hour_series, weekday_series


def compute_transaction_counts(df):
    send_count = df.groupby("from_acct").size().rename("send_txn_count")
    recv_count = df.groupby("to_acct").size().rename("recv_txn_count")
    return send_count, recv_count


def compute_counterparty_diversity(df):
    send_div = (
        df.groupby("from_acct")["to_acct"].nunique().rename("send_counterparty_diversity")
    )
    recv_div = (
        df.groupby("to_acct")["from_acct"].nunique().rename("recv_counterparty_diversity")
    )
    return send_div, recv_div


def compute_time_behavior(df):
    hours, weekdays = add_time_columns(df)
    df = df.copy()
    df["txn_hour"] = hours
    df["txn_weekday"] = weekdays

    def ratio(group_col, time_col, mask, name):
        if group_col not in df.columns:
            return pd.Series(dtype=float)
        series = df[mask].groupby(group_col).size()
        total = df.groupby(group_col).size()
        ratio_series = (series / total).fillna(0.0)
        ratio_series.name = name
        return ratio_series

    night_mask = df["txn_hour"].between(0, 6)
    weekend_mask = df["txn_weekday"].isin([5, 6])

    night_ratio_send = ratio("from_acct", "txn_hour", night_mask, "send_night_ratio")
    weekend_ratio_send = ratio("from_acct", "txn_weekday", weekend_mask, "send_weekend_ratio")
    night_ratio_recv = ratio("to_acct", "txn_hour", night_mask, "recv_night_ratio")
    weekend_ratio_recv = ratio("to_acct", "txn_weekday", weekend_mask, "recv_weekend_ratio")

    return night_ratio_send, weekend_ratio_send, night_ratio_recv, weekend_ratio_recv


def compute_anomaly_ratio(df, amt_col="txn_amt"):
    if amt_col not in df.columns:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    q1, q3 = df[amt_col].quantile([0.25, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        threshold_high = df[amt_col].quantile(0.95)
    else:
        threshold_high = q3 + 1.5 * iqr
    anomaly_mask = df[amt_col] > threshold_high

    def ratio(group_col, name):
        if group_col not in df.columns:
            return pd.Series(dtype=float)
        anomaly_counts = df[anomaly_mask].groupby(group_col).size()
        total_counts = df.groupby(group_col).size()
        ratio_series = (anomaly_counts / total_counts).fillna(0.0)
        ratio_series.name = name
        return ratio_series

    return ratio("from_acct", "send_anomaly_ratio"), ratio("to_acct", "recv_anomaly_ratio")


def compute_graph_features(df):
    graph = nx.DiGraph()
    edge_weights = defaultdict(float)
    for _, row in df.iterrows():
        src = row.get("from_acct")
        dst = row.get("to_acct")
        amt = row.get("txn_amt", 1.0)
        if pd.notna(src) and pd.notna(dst):
            edge_weights[(src, dst)] += amt
    for (src, dst), weight in edge_weights.items():
        graph.add_edge(src, dst, weight=weight)
    pagerank = nx.pagerank(graph, weight="weight") if graph.number_of_nodes() else {}
    out_degree = dict(graph.out_degree(weight="weight"))
    in_degree = dict(graph.in_degree(weight="weight"))
    pr_series = pd.Series(pagerank, name="pagerank").reset_index().rename(columns={"index": "acct"})
    out_series = pd.Series(out_degree, name="out_degree").reset_index().rename(columns={"index": "acct"})
    in_series = pd.Series(in_degree, name="in_degree").reset_index().rename(columns={"index": "acct"})
    graph_features = pd.merge(pr_series, out_series, on="acct", how="outer")
    graph_features = pd.merge(graph_features, in_series, on="acct", how="outer")
    return graph_features.fillna(0)


def build_feature_dataframe(df_txn):
    send_count, recv_count = compute_transaction_counts(df_txn)
    send_div, recv_div = compute_counterparty_diversity(df_txn)
    time_feats = compute_time_behavior(df_txn)
    send_anom, recv_anom = compute_anomaly_ratio(df_txn)
    graph_feats = compute_graph_features(df_txn)

    feature_df = pd.DataFrame({"acct": pd.concat([df_txn["from_acct"], df_txn["to_acct"]]).unique()})
    aggregations = [
        send_count,
        recv_count,
        send_div,
        recv_div,
        send_anom,
        recv_anom,
        *time_feats,
    ]
    for agg in aggregations:
        if agg is not None and not agg.empty:
            feature_df = feature_df.merge(agg.reset_index().rename(columns={agg.index.name: "acct"}), on="acct", how="left")
    feature_df = feature_df.merge(graph_feats, on="acct", how="left")
    feature_df = feature_df.fillna(0)
    return feature_df


def evaluate_f1(df_features, df_alert, df_test, label):
    X_train, _, y_train = TrainTestSplit(df_features, df_alert, df_test)
    feature_cols = X_train.drop(columns=["acct"])
    X_tr, X_val, y_tr, y_val = train_test_split(
        feature_cols,
        y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train,
    )
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_val)
    score = f1_score(y_val, y_pred)
    print(f"[F1] {label}: {score:.4f}")
    return score


def compare_features(df_txn, df_alert, df_predict):
    print("=== Baseline vs. Engineered Feature Comparison ===")
    base_features = PreProcessing(df_txn)
    baseline_f1 = evaluate_f1(base_features, df_alert, df_predict, "Baseline (原始特徵)")

    engineered = build_feature_dataframe(df_txn)
    merged = base_features.merge(engineered, on="acct", how="left").fillna(0)
    engineered_f1 = evaluate_f1(merged, df_alert, df_predict, "Engineered (新增特徵)")

    print(f"[F1] Baseline: {baseline_f1:.4f}, Engineered: {engineered_f1:.4f}")


def main():
    df_txn, df_alert, df_predict = load_datasets(DEFAULT_DATA_DIR)
    compare_features(df_txn, df_alert, df_predict)


if __name__ == "__main__":
    main()
