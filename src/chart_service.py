"""Chart generation helpers for Streamlit."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.constants import FEATURE_LABELS, MODEL_LABELS
from src.font_config import get_chinese_font_properties, setup_chinese_font

CHINESE_FONT = setup_chinese_font()
FONT_PROP = get_chinese_font_properties()
sns.set_theme(
    style="whitegrid",
    rc={
        "font.sans-serif": [CHINESE_FONT],
        "axes.unicode_minus": False,
    },
)


def _apply_font_to_axes(ax: plt.Axes) -> None:
    """Ensure all text on an axes uses the Chinese font."""
    if FONT_PROP is None:
        return
    if ax.get_title():
        ax.set_title(ax.get_title(), fontproperties=FONT_PROP)
    if ax.get_xlabel():
        ax.set_xlabel(ax.get_xlabel(), fontproperties=FONT_PROP)
    if ax.get_ylabel():
        ax.set_ylabel(ax.get_ylabel(), fontproperties=FONT_PROP)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(FONT_PROP)
    legend = ax.get_legend()
    if legend:
        for text in legend.get_texts():
            text.set_fontproperties(FONT_PROP)
        title = legend.get_title()
        if title:
            title.set_fontproperties(FONT_PROP)


def _finalize(fig: plt.Figure) -> plt.Figure:
    for ax in fig.axes:
        _apply_font_to_axes(ax)
    fig.tight_layout()
    return fig


def _translate_features(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    if "feature" in result.columns:
        result["feature"] = result["feature"].map(lambda x: FEATURE_LABELS.get(x, x))
    return result


def _translate_models(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    if "model" in result.columns:
        result["model"] = result["model"].map(lambda x: MODEL_LABELS.get(x, x))
    return result


def plot_weather_bar(data: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=data, x="weather_label", y="avg_cnt", hue="weather_label", ax=ax, legend=False)
    ax.set_title("不同天氣狀況的平均租借量")
    ax.set_xlabel("天氣狀況")
    ax.set_ylabel("平均租借量（輛/時）")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _finalize(fig)


def plot_temp_scatter(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df, x="temp", y="cnt", alpha=0.25, ax=ax)
    ax.set_title("溫度與租借量關係")
    ax.set_xlabel("溫度（正規化）")
    ax.set_ylabel("總租借量（輛/時）")
    return _finalize(fig)


def plot_user_type_lines(data: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(data["hr"], data["casual"], marker="o", label="臨時用戶")
    ax.plot(data["hr"], data["registered"], marker="o", label="註冊用戶")
    ax.set_title("24 小時臨時用戶與註冊用戶平均租借量")
    ax.set_xlabel("小時")
    ax.set_ylabel("平均租借量（輛/時）")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(title="用戶類型")
    return _finalize(fig)


def plot_temp_weather_grouped(data: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=data, x="temp_bin", y="avg_cnt", hue="weather_label", ax=ax)
    ax.set_title("溫度區間與天氣對租借量的共同影響")
    ax.set_xlabel("溫度區間")
    ax.set_ylabel("平均租借量（輛/時）")
    ax.legend(title="天氣狀況")
    return _finalize(fig)


def plot_workingday_weather(data: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=data, x="weather_label", y="avg_cnt", hue="weather_label", ax=ax, legend=False)
    ax.set_title("工作日在不同天氣下的平均租借量")
    ax.set_xlabel("天氣狀況")
    ax.set_ylabel("平均租借量（輛/時）")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _finalize(fig)


def plot_hourly_line(data: pd.DataFrame, title: str = "各小時平均租借量") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(data["hr"], data["avg_cnt"], marker="o")
    ax.set_title(title)
    ax.set_xlabel("小時")
    ax.set_ylabel("平均租借量（輛/時）")
    ax.set_xticks(range(0, 24, 2))
    return _finalize(fig)


def plot_scenario_comparison(data: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=data, x="scenario", y="predicted_cnt", hue="scenario", ax=ax, legend=False)
    ax.set_title("情境模擬預測比較")
    ax.set_xlabel("情境")
    ax.set_ylabel("預測租借量（輛/時）")
    return _finalize(fig)


def plot_feature_importance(data: pd.DataFrame) -> plt.Figure:
    translated = _translate_features(data)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(
        data=translated,
        y="feature",
        x="importance",
        hue="feature",
        ax=ax,
        legend=False,
    )
    ax.set_title("模型特徵重要性")
    ax.set_xlabel("重要性")
    ax.set_ylabel("特徵")
    return _finalize(fig)


def plot_model_comparison(data: pd.DataFrame) -> plt.Figure:
    translated = _translate_models(data)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.barplot(data=translated, x="model", y="r2", hue="model", ax=axes[0], legend=False)
    axes[0].set_title("模型決定係數（R²）比較")
    axes[0].set_xlabel("模型")
    axes[0].set_ylabel("R²")
    plt.setp(axes[0].get_xticklabels(), rotation=15, ha="right")

    sns.barplot(data=translated, x="model", y="mae", hue="model", ax=axes[1], legend=False)
    axes[1].set_title("模型平均絕對誤差（MAE）比較")
    axes[1].set_xlabel("模型")
    axes[1].set_ylabel("MAE")
    plt.setp(axes[1].get_xticklabels(), rotation=15, ha="right")
    return _finalize(fig)
