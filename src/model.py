"""Machine learning training and prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from src.constants import FEATURE_COLUMNS, MODEL_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "bike_model.pkl"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.pkl"


def build_model(model_name: str):
    """Create a sklearn regressor by name."""
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=50,
            max_depth=16,
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }
    if model_name not in models:
        raise ValueError(f"不支援的模型：{model_name}")
    return models[model_name]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract model feature columns."""
    return df[FEATURE_COLUMNS].copy()


def evaluate_model(model, x_test, y_test) -> dict[str, float]:
    """Compute regression metrics."""
    predictions = model.predict(x_test)
    return {
        "r2": float(r2_score(y_test, predictions)),
        "mae": float(mean_absolute_error(y_test, predictions)),
    }


def get_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    """Return feature importance if the model supports it."""
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_)
    else:
        return pd.DataFrame({"feature": feature_names, "importance": [0.0] * len(feature_names)})

    importance = pd.DataFrame({"feature": feature_names, "importance": values})
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)


def train_all_models(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[object, pd.DataFrame, dict]:
    """Train and compare models, returning the best one."""
    x = prepare_features(df)
    y = df["cnt"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    comparison_rows = []
    best_model = None
    best_name = ""
    best_r2 = -np.inf

    for name in MODEL_NAMES:
        model = build_model(name)
        model.fit(x_train, y_train)
        metrics = evaluate_model(model, x_test, y_test)
        comparison_rows.append(
            {
                "model": name,
                "r2": metrics["r2"],
                "mae": metrics["mae"],
            }
        )
        if metrics["r2"] > best_r2:
            best_r2 = metrics["r2"]
            best_model = model
            best_name = name

    comparison = pd.DataFrame(comparison_rows).sort_values("r2", ascending=False)
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": comparison.set_index("model").loc[best_name].to_dict(),
        "comparison": comparison,
        "feature_importance": get_feature_importance(best_model, FEATURE_COLUMNS),
    }
    return best_model, comparison, artifact


def save_model_artifact(artifact: dict, model_path: Path | None = None) -> Path:
    """Persist trained model and metadata."""
    path = model_path or DEFAULT_MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return path


def load_model_artifact(model_path: Path | None = None) -> dict:
    """Load trained model artifact."""
    path = model_path or DEFAULT_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"找不到模型檔：{path}\n請先執行：python -m src.train_model"
        )
    return joblib.load(path)


def build_input_frame(
    *,
    hr: int,
    season: int,
    holiday: int,
    workingday: int,
    weathersit: int,
    temp: float,
    atemp: float,
    hum: float,
    windspeed: float,
) -> pd.DataFrame:
    """Build a single-row feature dataframe for prediction."""
    return pd.DataFrame(
        [
            {
                "hr": hr,
                "season": season,
                "holiday": holiday,
                "workingday": workingday,
                "weathersit": weathersit,
                "temp": temp,
                "atemp": atemp,
                "hum": hum,
                "windspeed": windspeed,
            }
        ]
    )


def predict_rentals(artifact: dict, features: pd.DataFrame) -> float:
    """Predict hourly rentals."""
    model = artifact["model"]
    columns = artifact["feature_columns"]
    return float(model.predict(features[columns])[0])


def estimate_prediction_interval(artifact: dict, prediction: float) -> tuple[float, float]:
    """Estimate a simple interval using model MAE."""
    mae = artifact["metrics"]["mae"]
    lower = max(0.0, prediction - mae)
    upper = prediction + mae
    return lower, upper
