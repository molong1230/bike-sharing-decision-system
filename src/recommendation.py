"""Rule-based recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.analytics import historical_baseline
from src.constants import SEASON_LABELS, WEATHER_LABELS
from src.model import estimate_prediction_interval


@dataclass
class RecommendationResult:
    level: str
    title: str
    message: str
    predicted_cnt: float
    lower_bound: float
    upper_bound: float
    historical_mean: float
    diff_from_mean: float


def classify_demand(predicted: float, baseline: dict[str, float]) -> str:
    """Classify demand level against historical percentiles."""
    if predicted >= baseline["p75"]:
        return "尖峰"
    if predicted <= baseline["p25"]:
        return "離峰"
    return "一般"


def build_recommendation(
    df: pd.DataFrame,
    artifact: dict,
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
) -> RecommendationResult:
    """Generate rental recommendation for a scenario."""
    from src.model import build_input_frame, predict_rentals

    features = build_input_frame(
        hr=hr,
        season=season,
        holiday=holiday,
        workingday=workingday,
        weathersit=weathersit,
        temp=temp,
        atemp=atemp,
        hum=hum,
        windspeed=windspeed,
    )
    predicted = predict_rentals(artifact, features)
    lower, upper = estimate_prediction_interval(artifact, predicted)
    baseline = historical_baseline(df, hr, workingday, weathersit)
    diff = predicted - baseline["mean"]
    level = classify_demand(predicted, baseline)

    weather = WEATHER_LABELS.get(weathersit, str(weathersit))
    day_type = "工作日" if workingday == 1 else "假日"
    season_label = SEASON_LABELS.get(season, str(season))

    if weathersit >= 3:
        title = "不建議租借"
        message = (
            f"{day_type} {hr}:00、{season_label}、天氣「{weather}」。"
            f"預估租借量 {predicted:.0f} 輛（{lower:.0f}~{upper:.0f}），"
            "天氣狀況較差，建議改期或改用其他交通方式。"
        )
    elif level == "尖峰":
        title = "尖峰時段，建議提早"
        message = (
            f"{day_type} {hr}:00、{season_label}、天氣「{weather}」。"
            f"預估租借量 {predicted:.0f} 輛，高於歷史平均 {baseline['mean']:.0f} 輛"
            f"（+{diff:.0f}）。站點可能較繁忙，建議提早借車。"
        )
    elif level == "離峰":
        title = "離峰時段，站點較空"
        message = (
            f"{day_type} {hr}:00、{season_label}、天氣「{weather}」。"
            f"預估租借量 {predicted:.0f} 輛，低於歷史平均 {baseline['mean']:.0f} 輛"
            f"（{diff:.0f}）。適合輕鬆租借。"
        )
    else:
        title = "一般時段，可正常租借"
        message = (
            f"{day_type} {hr}:00、{season_label}、天氣「{weather}」。"
            f"預估租借量 {predicted:.0f} 輛，接近歷史平均 {baseline['mean']:.0f} 輛。"
        )

    return RecommendationResult(
        level=level,
        title=title,
        message=message,
        predicted_cnt=predicted,
        lower_bound=lower,
        upper_bound=upper,
        historical_mean=baseline["mean"],
        diff_from_mean=diff,
    )


def compare_scenarios(
    df: pd.DataFrame,
    artifact: dict,
    scenario_a: dict,
    scenario_b: dict,
    label_a: str,
    label_b: str,
) -> pd.DataFrame:
    """Compare two what-if scenarios."""
    from src.model import build_input_frame, predict_rentals

    rows = []
    for label, scenario in [(label_a, scenario_a), (label_b, scenario_b)]:
        features = build_input_frame(**scenario)
        predicted = predict_rentals(artifact, features)
        baseline = historical_baseline(
            df,
            scenario["hr"],
            scenario["workingday"],
            scenario["weathersit"],
        )
        rows.append(
            {
                "scenario": label,
                "predicted_cnt": predicted,
                "historical_mean": baseline["mean"],
            }
        )
    result = pd.DataFrame(rows)
    result["difference"] = result["predicted_cnt"].diff().fillna(0)
    return result
