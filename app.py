"""Streamlit app for bike sharing analytics and decision support."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.analytics import (
    average_rentals_by_hour,
    average_rentals_by_weather,
    filter_dataframe,
    generate_insights,
    get_off_peak_hours,
    get_peak_hours,
    temp_weather_cross_analysis,
    user_type_by_hour,
    workingday_weather_analysis,
)
from src.chart_service import (
    plot_feature_importance,
    plot_hourly_line,
    plot_model_comparison,
    plot_scenario_comparison,
    plot_temp_scatter,
    plot_temp_weather_grouped,
    plot_user_type_lines,
    plot_weather_bar,
    plot_workingday_weather,
)
from src.constants import FEATURE_LABELS, MODEL_LABELS, SEASON_LABELS, WEATHER_LABELS
from src.data_loader import load_hourly_data
from src.export_service import export_summary
from src.model import load_model_artifact
from src.recommendation import build_recommendation, compare_scenarios

PROJECT_ROOT = Path(__file__).resolve().parent
EXPORT_DIR = PROJECT_ROOT / "exports"


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_hourly_data()


@st.cache_resource
def get_model():
    return load_model_artifact()


def default_scenario(df: pd.DataFrame) -> dict:
    """Pick median values as a reasonable default scenario."""
    row = df.median(numeric_only=True)
    return {
        "hr": 18,
        "season": 2,
        "holiday": 0,
        "workingday": 1,
        "weathersit": 1,
        "temp": float(row["temp"]),
        "atemp": float(row["atemp"]),
        "hum": float(row["hum"]),
        "windspeed": float(row["windspeed"]),
    }


def format_model_name(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def format_peak_table(data: pd.DataFrame) -> pd.DataFrame:
    return data.rename(
        columns={
            "hr": "小時",
            "avg_cnt": "平均租借量",
        }
    )


def format_comparison_table(data: pd.DataFrame) -> pd.DataFrame:
    return data.rename(
        columns={
            "scenario": "情境",
            "predicted_cnt": "預測租借量",
            "historical_mean": "歷史平均",
            "difference": "差異",
        }
    )


def format_model_table(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    if "model" in result.columns:
        result["model"] = result["model"].map(lambda x: MODEL_LABELS.get(x, x))
    return result.rename(
        columns={
            "model": "模型",
            "r2": "R²",
            "mae": "MAE",
        }
    )


def format_importance_table(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    if "feature" in result.columns:
        result["feature"] = result["feature"].map(lambda x: FEATURE_LABELS.get(x, x))
    return result.rename(
        columns={
            "feature": "特徵",
            "importance": "重要性",
        }
    )


def render_sidebar(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("資料篩選")
    season = st.sidebar.selectbox(
        "季節",
        options=[None, 1, 2, 3, 4],
        format_func=lambda x: "全部" if x is None else SEASON_LABELS[x],
    )
    workingday = st.sidebar.selectbox(
        "日期類型",
        options=[None, 0, 1],
        format_func=lambda x: "全部" if x is None else ("工作日" if x == 1 else "假日"),
    )
    weathersit = st.sidebar.selectbox(
        "天氣",
        options=[None, 1, 2, 3, 4],
        format_func=lambda x: "全部" if x is None else WEATHER_LABELS.get(x, str(x)),
    )
    hr_range = st.sidebar.slider("小時範圍", 0, 23, (0, 23))
    return filter_dataframe(
        df,
        season=season,
        workingday=workingday,
        weathersit=weathersit,
        hr_range=hr_range,
    )


def render_scenario_inputs(prefix: str, defaults: dict) -> dict:
    col1, col2, col3 = st.columns(3)
    with col1:
        hr = st.number_input(f"{prefix} 小時", 0, 23, defaults["hr"], key=f"{prefix}_hr")
        season = st.selectbox(
            f"{prefix} 季節",
            options=[1, 2, 3, 4],
            index=[1, 2, 3, 4].index(defaults["season"]),
            format_func=lambda x: SEASON_LABELS[x],
            key=f"{prefix}_season",
        )
        holiday = st.selectbox(
            f"{prefix} 是否假日",
            options=[0, 1],
            index=defaults["holiday"],
            format_func=lambda x: "否" if x == 0 else "是",
            key=f"{prefix}_holiday",
        )
    with col2:
        workingday = st.selectbox(
            f"{prefix} 工作日",
            options=[0, 1],
            index=defaults["workingday"],
            format_func=lambda x: "假日" if x == 0 else "工作日",
            key=f"{prefix}_workingday",
        )
        weathersit = st.selectbox(
            f"{prefix} 天氣",
            options=[1, 2, 3, 4],
            index=[1, 2, 3, 4].index(defaults["weathersit"]),
            format_func=lambda x: WEATHER_LABELS[x],
            key=f"{prefix}_weather",
        )
        temp = st.slider(
            f"{prefix} 溫度（正規化）",
            0.0,
            1.0,
            float(defaults["temp"]),
            key=f"{prefix}_temp",
        )
    with col3:
        atemp = st.slider(
            f"{prefix} 體感溫度（正規化）",
            0.0,
            1.0,
            float(defaults["atemp"]),
            key=f"{prefix}_atemp",
        )
        hum = st.slider(
            f"{prefix} 濕度（正規化）",
            0.0,
            1.0,
            float(defaults["hum"]),
            key=f"{prefix}_hum",
        )
        windspeed = st.slider(
            f"{prefix} 風速（正規化）",
            0.0,
            0.85,
            float(defaults["windspeed"]),
            key=f"{prefix}_wind",
        )

    return {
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


def main() -> None:
    st.set_page_config(
        page_title="共享單車租借分析與決策系統",
        page_icon="🚲",
        layout="wide",
    )
    st.title("共享單車租借分析與決策系統")
    st.caption("互動式資料分析 · 機器學習預測 · 情境模擬 · 決策建議")

    try:
        df = get_data()
        artifact = get_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("請在專案根目錄執行：`python -m src.train_model`")
        st.stop()

    filtered_df = render_sidebar(df)

    st.sidebar.markdown("---")
    st.sidebar.metric("資料筆數", f"{len(filtered_df):,}")
    st.sidebar.metric("最佳模型", format_model_name(artifact["model_name"]))
    st.sidebar.metric("決定係數 R²", f"{artifact['metrics']['r2']:.3f}")
    st.sidebar.metric("平均絕對誤差 MAE", f"{artifact['metrics']['mae']:.1f}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["互動分析", "預測與建議", "情境模擬比較", "模型表現", "自動洞察"]
    )

    with tab1:
        st.subheader("互動式資料分析")
        if filtered_df.empty:
            st.warning("目前篩選條件下沒有資料，請調整側邊欄。")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(plot_weather_bar(average_rentals_by_weather(filtered_df)))
                st.pyplot(plot_user_type_lines(user_type_by_hour(filtered_df)))
            with c2:
                st.pyplot(plot_hourly_line(average_rentals_by_hour(filtered_df)))
                st.pyplot(plot_workingday_weather(workingday_weather_analysis(filtered_df)))

            c3, c4 = st.columns(2)
            with c3:
                st.pyplot(plot_temp_scatter(filtered_df))
            with c4:
                st.pyplot(plot_temp_weather_grouped(temp_weather_cross_analysis(filtered_df)))

    with tab2:
        st.subheader("租借量預測與決策建議")
        defaults = default_scenario(df)
        scenario = render_scenario_inputs("預測", defaults)

        if st.button("產生預測與建議", type="primary"):
            result = build_recommendation(df, artifact, **scenario)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("需求等級", result.level)
            m2.metric("預測租借量", f"{result.predicted_cnt:.0f}")
            m3.metric("預測區間", f"{result.lower_bound:.0f} ~ {result.upper_bound:.0f}")
            m4.metric("與歷史平均差異", f"{result.diff_from_mean:+.0f}")

            st.success(result.title)
            st.write(result.message)

    with tab3:
        st.subheader("情境模擬比較")
        defaults = default_scenario(df)
        st.markdown("設定兩組情境，比較預測租借量的差異。")
        scenario_a = render_scenario_inputs("情境甲", defaults)
        scenario_b_defaults = defaults.copy()
        scenario_b_defaults["weathersit"] = 3
        scenario_b = render_scenario_inputs("情境乙", scenario_b_defaults)

        if st.button("開始比較", type="primary"):
            comparison = compare_scenarios(
                df,
                artifact,
                scenario_a,
                scenario_b,
                label_a="情境甲",
                label_b="情境乙",
            )
            st.dataframe(format_comparison_table(comparison), use_container_width=True)
            st.pyplot(plot_scenario_comparison(comparison))

            diff = comparison.iloc[1]["predicted_cnt"] - comparison.iloc[0]["predicted_cnt"]
            st.info(f"情境乙比情境甲 {'多' if diff >= 0 else '少'} {abs(diff):.0f} 輛/時")

    with tab4:
        st.subheader("模型訓練結果")
        comparison = artifact["comparison"]
        importance = artifact["feature_importance"]

        c1, c2 = st.columns([1, 1])
        with c1:
            st.pyplot(plot_model_comparison(comparison))
        with c2:
            st.pyplot(plot_feature_importance(importance))

        st.markdown("### 模型比較表")
        st.dataframe(format_model_table(comparison), use_container_width=True)
        st.markdown("### 特徵重要性")
        st.dataframe(format_importance_table(importance), use_container_width=True)

    with tab5:
        st.subheader("自動分析洞察")
        insights = generate_insights(filtered_df if not filtered_df.empty else df)
        for item in insights:
            st.markdown(f"- {item}")

        st.markdown("### 尖峰與離峰時段")
        c1, c2 = st.columns(2)
        source_df = filtered_df if not filtered_df.empty else df
        with c1:
            st.markdown("**尖峰前 5 名**")
            st.dataframe(format_peak_table(get_peak_hours(source_df)), use_container_width=True)
        with c2:
            st.markdown("**離峰前 5 名**")
            st.dataframe(format_peak_table(get_off_peak_hours(source_df)), use_container_width=True)

        if st.button("匯出分析摘要 txt"):
            EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            output = export_summary(df, artifact, EXPORT_DIR / "analysis_summary.txt")
            st.success(f"已匯出：{output}")


if __name__ == "__main__":
    main()
