@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "models\bike_model.pkl" (
    echo 首次執行，正在訓練模型...
    py -3 -m src.train_model
)
echo 啟動 Streamlit...
py -3 -m streamlit run app.py
