"""特徴量の作り方。データセット作成（01）と予測API（api.py）の両方がここを使う。

同じ関数を使うことで、「学習のときと予測のときで特徴量の作り方がずれる」事故を防ぐ。
"""
import jpholiday
import numpy as np
import pandas as pd

TARGET = "demand_mw"

CALENDAR_FEATURES = ["hour", "dayofweek", "month", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
                     "is_offday", "is_holiday", "prev_day_offday"]
WEATHER_FEATURES = ["temp", "precip", "sunshine", "humidity", "cooling_degree", "heating_degree",
                    "discomfort_index", "temp_day_max", "temp_day_mean"]
LAG_FEATURES = ["lag_24h", "lag_48h", "lag_168h", "prev_day_mean", "prev_day_max"]
ALL_FEATURES = CALENDAR_FEATURES + WEATHER_FEATURES + LAG_FEATURES


def is_offday(day):
    """土日・祝日・年末年始（12/29〜1/3）を休日とみなす。"""
    return (day.day_of_week >= 5) | jpholiday.is_holiday(day) | (
        (day.month == 12 and day.day >= 29) or (day.month == 1 and day.day <= 3))


def add_calendar_features(df):
    idx = df.index
    df["hour"] = idx.hour
    df["dayofweek"] = idx.day_of_week
    df["month"] = idx.month
    # 時刻と季節は「ぐるっと一周する」量なので、円の上の座標（sin, cos）でも表す
    df["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * idx.day_of_year / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * idx.day_of_year / 365.25)

    days = pd.Series(pd.to_datetime(idx.date).unique())
    offday = pd.Series([is_offday(d) for d in days], index=days)
    holiday = pd.Series([jpholiday.is_holiday(d) for d in days], index=days)
    day_index = pd.to_datetime(idx.date)
    df["is_offday"] = offday.reindex(day_index).to_numpy().astype(int)
    df["is_holiday"] = holiday.reindex(day_index).to_numpy().astype(int)
    df["prev_day_offday"] = offday.shift(1).reindex(day_index).to_numpy(dtype=float)
    return df


def add_weather_features(df):
    # 冷房・暖房が効き始める温度を超えた分（線形回帰で「V字」の関係を表すため）
    df["cooling_degree"] = (df["temp"] - 22).clip(lower=0)
    df["heating_degree"] = (16 - df["temp"]).clip(lower=0)
    # 不快指数: 気温と湿度から「蒸し暑さ」を表す
    df["discomfort_index"] = 0.81 * df["temp"] + 0.01 * df["humidity"] * (0.99 * df["temp"] - 14.3) + 46.3
    day = df.index.normalize()
    df["temp_day_max"] = df.groupby(day)["temp"].transform("max")
    df["temp_day_mean"] = df.groupby(day)["temp"].transform("mean")
    return df


def add_lag_features(df):
    demand = df[TARGET]
    df["lag_24h"] = demand.shift(24)    # 前日の同じ時刻
    df["lag_48h"] = demand.shift(48)    # 2日前の同じ時刻
    df["lag_168h"] = demand.shift(168)  # 1週間前の同じ時刻
    daily = demand.groupby(df.index.normalize()).agg(["mean", "max"])
    prev = daily.shift(1).reindex(df.index.normalize())
    df["prev_day_mean"] = prev["mean"].to_numpy()
    df["prev_day_max"] = prev["max"].to_numpy()
    return df


def build_features(df):
    """需要（demand_mw）と気象4項目を持つ1時間刻みの表に、すべての特徴量を加える。"""
    df = add_calendar_features(df)
    df = add_weather_features(df)
    return add_lag_features(df)
