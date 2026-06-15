"""Statistical analysis functions for bike sharing data."""

from __future__ import annotations

import pandas as pd


def average_rentals_by_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Average total rentals grouped by weather condition."""
    result = (
        df.groupby(["weathersit", "weather_label"], as_index=False)["cnt"]
        .mean()
        .rename(columns={"cnt": "avg_cnt"})
        .sort_values("weathersit")
    )
    return result


def average_rentals_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Average rentals by hour of day."""
    return (
        df.groupby("hr", as_index=False)["cnt"]
        .mean()
        .rename(columns={"cnt": "avg_cnt"})
        .sort_values("hr")
    )


def user_type_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Average casual vs registered rentals by hour."""
    return (
        df.groupby("hr", as_index=False)[["casual", "registered"]]
        .mean()
        .sort_values("hr")
    )


def workingday_weather_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Average rentals on working days by weather."""
    subset = df[df["workingday"] == 1]
    return (
        subset.groupby(["weathersit", "weather_label"], as_index=False)["cnt"]
        .mean()
        .rename(columns={"cnt": "avg_cnt"})
        .sort_values("weathersit")
    )


def temp_weather_cross_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Cross analysis of temperature bins and weather on rentals."""
    data = df.copy()
    data["temp_bin"] = pd.cut(
        data["temp"],
        bins=3,
        labels=["低溫", "中溫", "高溫"],
    )
    return (
        data.groupby(["temp_bin", "weather_label"], observed=False)["cnt"]
        .mean()
        .reset_index()
        .rename(columns={"cnt": "avg_cnt"})
    )


def filter_dataframe(
    df: pd.DataFrame,
    *,
    season: int | None = None,
    workingday: int | None = None,
    weathersit: int | None = None,
    hr_range: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Filter dataset by common dashboard controls."""
    filtered = df.copy()
    if season is not None:
        filtered = filtered[filtered["season"] == season]
    if workingday is not None:
        filtered = filtered[filtered["workingday"] == workingday]
    if weathersit is not None:
        filtered = filtered[filtered["weathersit"] == weathersit]
    if hr_range is not None:
        start, end = hr_range
        filtered = filtered[(filtered["hr"] >= start) & (filtered["hr"] <= end)]
    return filtered


def get_peak_hours(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Return top N hours by average rentals."""
    hourly = average_rentals_by_hour(df)
    return hourly.nlargest(top_n, "avg_cnt").reset_index(drop=True)


def get_off_peak_hours(df: pd.DataFrame, bottom_n: int = 5) -> pd.DataFrame:
    """Return bottom N hours by average rentals."""
    hourly = average_rentals_by_hour(df)
    return hourly.nsmallest(bottom_n, "avg_cnt").reset_index(drop=True)


def historical_baseline(
    df: pd.DataFrame,
    hour: int,
    workingday: int,
    weathersit: int,
) -> dict[str, float]:
    """Historical average and percentile stats for a scenario."""
    subset = df[
        (df["hr"] == hour)
        & (df["workingday"] == workingday)
        & (df["weathersit"] == weathersit)
    ]
    if subset.empty:
        subset = df[df["hr"] == hour]
    return {
        "mean": float(subset["cnt"].mean()),
        "median": float(subset["cnt"].median()),
        "p25": float(subset["cnt"].quantile(0.25)),
        "p75": float(subset["cnt"].quantile(0.75)),
        "std": float(subset["cnt"].std(ddof=0)),
        "sample_size": int(len(subset)),
    }


def generate_insights(df: pd.DataFrame) -> list[str]:
    """Generate rule-based textual insights from the dataset."""
    weather_stats = average_rentals_by_weather(df)
    best_weather = weather_stats.loc[weather_stats["avg_cnt"].idxmax()]
    worst_weather = weather_stats.loc[weather_stats["avg_cnt"].idxmin()]

    hourly = average_rentals_by_hour(df)
    peak_hour = int(hourly.loc[hourly["avg_cnt"].idxmax(), "hr"])
    off_hour = int(hourly.loc[hourly["avg_cnt"].idxmin(), "hr"])

    work_avg = df[df["workingday"] == 1]["cnt"].mean()
    holiday_avg = df[df["workingday"] == 0]["cnt"].mean()

    corr = df["temp"].corr(df["cnt"])

    return [
        f"天氣為「{best_weather['weather_label']}」時平均租借量最高（{best_weather['avg_cnt']:.0f} 輛/時）。",
        f"天氣為「{worst_weather['weather_label']}」時平均租借量最低（{worst_weather['avg_cnt']:.0f} 輛/時）。",
        f"尖峰時段出現在 {peak_hour}:00，離峰時段約在 {off_hour}:00。",
        f"工作日平均租借量 {work_avg:.0f}，假日平均 {holiday_avg:.0f}。",
        f"溫度與租借量相關係數為 {corr:.2f}，溫度越高通常租借意願越高。",
    ]
