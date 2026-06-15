"""Data loading and preprocessing utilities."""

from pathlib import Path

import pandas as pd

from src.constants import SEASON_LABELS, WEATHER_LABELS, WEEKDAY_LABELS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"


def load_hourly_data(data_path: Path | str | None = None) -> pd.DataFrame:
    """Load hourly bike sharing dataset and attach semantic labels."""
    path = Path(data_path) if data_path else DEFAULT_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"找不到資料檔：{path}\n"
            "請確認 data/hour.csv 存在，或執行 train_model.py 前先下載資料集。"
        )

    df = pd.read_csv(path)
    df["season_label"] = df["season"].map(SEASON_LABELS)
    df["weather_label"] = df["weathersit"].map(WEATHER_LABELS)
    df["weekday_label"] = df["weekday"].map(WEEKDAY_LABELS)
    df["workingday_label"] = df["workingday"].map({0: "假日", 1: "工作日"})
    df["holiday_label"] = df["holiday"].map({0: "非假日", 1: "假日"})
    return df


def denormalize_temp(temp_norm: float) -> float:
    """Convert normalized temperature back to Celsius (approx.)."""
    return temp_norm * 41
