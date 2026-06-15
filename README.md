# 共享單車租借分析與決策系統

期末專題：在共享單車資料集基礎上，擴展為可互動、可預測、可模擬、可建議的分析系統。

## 功能

- **互動分析**：依季節、工作日、天氣、時段篩選並即時更新圖表
- **ML 預測**：多模型比較後選最佳模型，預測每小時租借量
- **What-if 模擬**：比較兩組情境的預測差異
- **決策建議**：依預測值與歷史基準輸出尖峰/離峰/不建議等建議
- **自動洞察**：從資料自動產生分析結論
- **匯出摘要**：一鍵匯出 txt 分析報告

## 環境需求

- Python 3.10+
- 相依套件見 `requirements.txt`

## 安裝

```bash
cd bike-decision-system
pip install -r requirements.txt
```

## 資料

專案已包含 `data/hour.csv`（UCI Bike Sharing Dataset）。

若缺少資料，可從以下來源下載並放到 `data/hour.csv`：
- [Kaggle - Bike Sharing Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/bike-sharing-dataset)
- [UCI - Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

## 使用方式

### 1. 訓練模型（首次必做）

```bash
python -m src.train_model
```

### 2. 啟動 Streamlit

```bash
streamlit run app.py
```

瀏覽器會開啟 `http://localhost:8501`

## 專案結構

```
bike-decision-system/
├── app.py                  # Streamlit 主程式
├── data/
│   └── hour.csv
├── models/
│   └── bike_model.pkl      # 訓練後產生
├── src/
│   ├── analytics.py        # 統計分析
│   ├── chart_service.py    # 圖表
│   ├── constants.py
│   ├── data_loader.py
│   ├── export_service.py
│   ├── model.py            # ML 訓練與預測
│   ├── recommendation.py   # 決策建議
│   └── train_model.py
├── exports/                # 匯出的摘要
└── requirements.txt
```

## Demo 建議流程

1. 在「互動分析」調整側邊欄篩選，展示圖表即時變化
2. 在「預測與建議」輸入 18 點、晴天，產生預測與建議
3. 在「What-if 比較」比較晴天 vs 小雨
4. 在「模型表現」展示多模型 R² / MAE 與特徵重要性
5. 在「自動洞察」匯出分析摘要
