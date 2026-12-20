"""各スクリプトで共通に使う、データの読み込み・期間の分割・評価指標・図の体裁。"""
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from config import DATASET_PATH, TEST_END, TEST_START, TRAIN_END, VALID_END, VALID_START

TARGET = "demand_mw"

CALENDAR_FEATURES = ["hour", "dayofweek", "month", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
                     "is_offday", "is_holiday", "prev_day_offday"]
WEATHER_FEATURES = ["temp", "precip", "sunshine", "humidity", "cooling_degree", "heating_degree",
                    "discomfort_index", "temp_day_max", "temp_day_mean"]
LAG_FEATURES = ["lag_24h", "lag_48h", "lag_168h", "prev_day_mean", "prev_day_max"]
ALL_FEATURES = CALENDAR_FEATURES + WEATHER_FEATURES + LAG_FEATURES

# 図の色（dataviz の参照パレット: 1 青 / 2 オレンジ / 3 緑青）
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_SUB, GRID = "#191919", "#666666", "#e5e5e5"


def load_dataset():
    return pd.read_csv(DATASET_PATH, parse_dates=["datetime"], index_col="datetime")


def split(df):
    """学習・検証・テストの3期間に分ける。"""
    train = df.loc[:TRAIN_END]
    valid = df.loc[VALID_START:VALID_END]
    test = df.loc[TEST_START:TEST_END]
    return train, valid, test


def evaluate(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    err = y_pred - y_true
    return {
        "MAE": np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "MAPE(%)": np.mean(np.abs(err) / y_true) * 100,
    }


def japanese_font():
    """OSごとに入っている日本語フォントのうち、最初に見つかったものを使う。"""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Yu Gothic", "Meiryo", "Hiragino Sans", "Noto Sans CJK JP"]:
        if name in installed:
            return name
    return "sans-serif"


def comma_axis(ax, axis="y"):
    """軸の数字に桁区切りのカンマを入れる。"""
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def spread_labels(values, min_gap):
    """線の右端に置くラベルが重ならないよう、縦位置を少しずつずらす。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for prev, cur in zip(order, order[1:]):
        placed[cur] = max(placed[cur], placed[prev] + min_gap)
    return placed


def setup_plot():
    plt.rcParams.update({
        "font.family": japanese_font(),
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SUB,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SUB,
        "ytick.color": TEXT_SUB,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })
