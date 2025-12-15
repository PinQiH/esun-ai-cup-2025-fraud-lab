# 實驗說明 – AI CUP 2025 警示帳戶偵測

本文彙整 `baseline.ipynb` 以及 `esun-ai-competition-2025-tutorial/` 內延伸腳本的主要實驗，協助追蹤各種策略對 F1-score 的影響。

## 1. 環境與資料
- **資料來源**：`dataset/40_初賽資料_V3 1/初賽資料/`，包含 `acct_transaction.csv`、`acct_alert.csv`、`acct_predict.csv`。
- **基本前處理 (`TransactionAlertClassifier.py`)**  
  - 針對每個帳戶計算匯出/匯入金額的總和、最大值、最小值、平均值。  
  - 合併帳戶是否為玉山戶 (`is_esun`)；訓練資料僅取玉山帳戶且不在預測清單中。  
  - 以 `train_test_split(test_size=0.2, stratify=y)` 製作驗證集。
- **所有實驗指標**均為 F1 score，並且在未標記帳戶上進行 validation（或 cross-validation）。

## 2. 基準模型
| 實驗 | 說明 | F1 |
| --- | --- | --- |
| Baseline | 單純使用統計特徵 + `DecisionTreeClassifier` | **0.1501** |

## 3. 資料品質與簡易轉換 (`DataQualityInspector.py`)
- 檢查缺失值：三個資料表皆無缺值。
- 重複交易：以 `from_acct/to_acct/txn_amt/(time)` 偵測，總計 216,960 列被標示重複。
- 極端金額：採 IQR 規則，偵測出大量超過 44,225 的交易。
- 新增 `txn_amt_log1p`、`txn_amt_zscore` 並聚合後重新評估。

| 特徵組合 | F1 |
| --- | --- |
| 原始特徵 | **0.1501** |
| + log / z-score | 0.1378 |

> 結論：單純的金額標準化未帶來改善，後續改走更完整的特徵工程方案。

## 4. 進階特徵工程 (`FeatureEngineeringComparison.py`)
- 新增特徵：交易筆數、對手帳戶多樣性、夜間/週末交易比例、異常金額比例、NetworkX 圖特徵（度數、PageRank）等。
- 結果：F1 提升至 **0.2259**。

## 5. Cross-Validation (`FeatureEngineeringKFold.py`)
| 模式 | Baseline F1 | Engineered F1 |
| --- | --- | --- |
| Stratified K-fold (5 折) | 0.1560 | **0.2727** |
| TimeSeriesSplit (5 折，依帳戶最早 `txn_date` 排序) | 0.1950 | **0.3576** |

> 之後的實驗均以 **Engineered + TimeSeriesSplit** (F1=0.3576) 為比較基準。

## 6. 類別不平衡處理 (`FeatureEngineeringImbalance.py`)
| 策略 | 說明 | F1 (TimeSeriesSplit) |
| --- | --- | --- |
| baseline | 不平衡處理 | **0.3576** |
| class_weight | `DecisionTree(class_weight='balanced')` | 0.1364 |
| SMOTE | `Pipeline(SMOTE -> DecisionTree)` | 0.3022 |
| SMOTE + Under | `SMOTE -> RandomUnderSampler -> DecisionTree` | 0.3022 |

> 由於正樣本僅佔 ~0.3%，但重採樣在時序切分上破壞了資料分佈，反而降低 F1，因此保留 baseline。

## 7. 模型與超參數搜尋 (`FeatureEngineeringModelSearch.py`)
- RandomForest：最佳組合 `n_estimators=400, max_depth=None, min_samples_leaf=10, max_features=0.5` → F1 = 0.2656。
- HistGradientBoosting：最佳組合 `learning_rate=0.05, max_depth=None, min_samples_leaf=40` → **F1 = 0.4384**。

> Boosting 模型相較於單棵決策樹有明顯提升。

## 8. Boosting 模型比較 (`FeatureEngineeringBoosting.py`)
| 模型 | F1 (TimeSeriesSplit) |
| --- | --- |
| DecisionTree | 0.3576 |
| XGBoost | **0.5190** |
| LightGBM | 0.5068 |
| CatBoost | 0.4959 |

> XGBoost 是目前最佳模型，也是後續門檻調整的基線。

## 9. 門檻掃描 (`FeatureEngineeringThreshold.py`)
- 針對可輸出機率的模型，在每折驗證集上掃描最多 200 個門檻，選擇 F1 最佳的值。
- **DecisionTree**：平均最佳門檻為 1.0，F1 從 0.3559 微幅提升至 0.3576（等同 baseline）。
- **XGBoost**：  
  - 預設門檻 0.5 → 平均 F1 = 0.5190。  
  - 掃描門檻後平均最佳門檻 ~0.305 → F1 提升至 **0.5874**。

> 對嚴重不平衡的資料，用 `predict_proba` 自動尋找門檻能顯著提升 XGBoost 的偵測能力。

## 10. 未來方向
1. **更多特徵**：例如資金流圖的社群偵測、時間窗口衍生變數、對手帳戶的警示比例。
2. **多模型融合**：集成 XGBoost、LightGBM、CatBoost，或使用 stacking/blending。
3. **更細緻的驗證**：以時間區段為基礎的 rolling-window 驗證，觀察模型的時間穩定性。
4. **部署與自動化**：建立 CLI/腳本自動重現完整流程（資料檢查 → 特徵 → 模型 → 門檻）。

此文件會隨著新的實驗同步更新，供日後撰寫報告或提交作品時參考。***
