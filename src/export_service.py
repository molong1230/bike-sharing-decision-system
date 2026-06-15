"""Export analysis summary to a text file."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.analytics import generate_insights, get_off_peak_hours, get_peak_hours


def export_summary(
    df: pd.DataFrame,
    artifact: dict,
    output_path: Path | str,
) -> Path:
    """Write a plain-text analysis summary."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    peak = get_peak_hours(df)
    off_peak = get_off_peak_hours(df)
    insights = generate_insights(df)

    lines = [
        "共享單車租借分析與決策系統 - 分析摘要",
        f"產生時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "【模型資訊】",
        f"最佳模型：{artifact['model_name']}",
        f"R²：{artifact['metrics']['r2']:.4f}",
        f"MAE：{artifact['metrics']['mae']:.2f}",
        "",
        "【尖峰時段 Top 5】",
        peak.to_string(index=False),
        "",
        "【離峰時段 Top 5】",
        off_peak.to_string(index=False),
        "",
        "【自動洞察】",
    ]
    lines.extend(f"- {item}" for item in insights)

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
