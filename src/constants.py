"""Shared constants and semantic label mappings."""

SEASON_LABELS = {
    1: "春季",
    2: "夏季",
    3: "秋季",
    4: "冬季",
}

WEATHER_LABELS = {
    1: "晴/少雲",
    2: "霧/陰",
    3: "小雨/雪",
    4: "大雨/大雪",
}

WEEKDAY_LABELS = {
    0: "週日",
    1: "週一",
    2: "週二",
    3: "週三",
    4: "週四",
    5: "週五",
    6: "週六",
}

FEATURE_COLUMNS = [
    "hr",
    "season",
    "holiday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]

FEATURE_LABELS = {
    "hr": "小時",
    "season": "季節",
    "holiday": "是否假日",
    "workingday": "是否工作日",
    "weathersit": "天氣狀況",
    "temp": "溫度",
    "atemp": "體感溫度",
    "hum": "濕度",
    "windspeed": "風速",
}

MODEL_NAMES = ["LinearRegression", "RandomForest", "GradientBoosting"]

MODEL_LABELS = {
    "LinearRegression": "線性迴歸",
    "RandomForest": "隨機森林",
    "GradientBoosting": "梯度提升",
}
