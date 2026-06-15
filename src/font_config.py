"""Configure matplotlib to display Chinese text on Windows."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


def setup_chinese_font() -> str:
    """Register a system Chinese font and apply it globally."""
    candidates = [
        Path(r"C:\Windows\Fonts\msjh.ttc"),   # 微軟正黑體
        Path(r"C:\Windows\Fonts\msjhbd.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),   # 微軟雅黑
        Path(r"C:\Windows\Fonts\msyhl.ttc"),
        Path(r"C:\Windows\Fonts\mingliu.ttc"),  # 細明體
        Path(r"C:\Windows\Fonts\kaiu.ttf"),     # 標楷體
    ]

    for font_path in candidates:
        if not font_path.exists():
            continue
        try:
            font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
            plt.rcParams.update(
                {
                    "font.family": "sans-serif",
                    "font.sans-serif": [font_name],
                    "axes.unicode_minus": False,
                }
            )
            return font_name
        except OSError:
            continue

    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


def get_chinese_font_properties():
    """Return FontProperties for explicit chart text rendering."""
    candidates = [
        Path(r"C:\Windows\Fonts\msjh.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\mingliu.ttc"),
    ]
    for font_path in candidates:
        if font_path.exists():
            return font_manager.FontProperties(fname=str(font_path))
    return None
