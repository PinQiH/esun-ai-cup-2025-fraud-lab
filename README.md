# AI CUP 2025 – Transaction Alert Experiments

這個工作目錄整理了我在玉山銀行 AI CUP 2025「AI 偵探出任務」競賽中的練習專案，主要包含：

- `esun-ai-competition-2025-tutorial/`：官方提供的範例程式與我撰寫的延伸工具，例如資料品質檢查、特徵工程比較、K-fold/TimeSeries 驗證、樣本不平衡處理，以及各種模型搜尋腳本（RandomForest、HistGB、XGBoost/LightGBM/CatBoost、門檻掃描等）。
- `dataset/`：比賽提供的訓練/測試資料。

## 如何開始
1. 建議建立虛擬環境並安裝需求：
   ```bash
   python -m venv aicup
   source aicup/bin/activate  # Windows 可改為 aicup\Scripts\activate
   pip install -r esun-ai-competition-2025-tutorial/requirements.txt
   ```
2. 將官方資料集放在 `dataset/40_初賽資料_V3 1/初賽資料/`（或依腳本常數調整路徑）。
3. 進入 `esun-ai-competition-2025-tutorial/` 執行不同腳本，例如：
   ```bash
   python TransactionAlertClassifier.py
   python FeatureEngineeringKFold.py
   python FeatureEngineeringBoosting.py
   python FeatureEngineeringThreshold.py
   ```

## 專案目的
這些腳本聚焦在探索各種提升 F1-score 的方法，包括：
- 不同特徵工程與圖特徵（交易筆數、對手帳戶多樣性、PageRank 等）。
- K-fold 與時間序列切分、資料品質檢查。
- SMOTE、class weight 等不平衡處理策略。
- Gradient Boosting / RandomForest / XGBoost / LightGBM / CatBoost 比較。
- 透過 `predict_proba` 掃描最佳 decision threshold。

