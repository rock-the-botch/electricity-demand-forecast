"""東京電力の需要実績と気象庁の観測値を1時間単位で結合し、特徴量を作って data/processed/dataset.csv に書き出す。

時刻の扱い
  - 東京電力の「0:00」は 0:00〜0:30 の平均。2コマを平均して「0時台」の値にする。
  - 気象庁の「1:00」は、気温・湿度なら1:00時点の値、降水量・日照時間なら 0:00〜1:00 の合計。
    どちらも「0時台」の天気として扱う（1時間ずらして結合する）。

予測の前提
  - 前日24時の時点で、翌日1日分（24時間）を予測する。
  - そのため、需要の過去の値は「24時間以上前」のものだけを使う。
  - 気象は本来なら予報を使うところを、観測値で代用している（README の注意点を参照）。
"""
import jpholiday
import numpy as np
import pandas as pd

from config import DATASET_PATH, PROCESSED_DIR, RAW_DIR


def read_tepco():
    frames = []
    for path in sorted((RAW_DIR / "tepco").glob("eria_jukyu_*.csv")):
        # 月によって文字コードが UTF-8 と Shift_JIS に分かれている
        for encoding in ("utf-8", "cp932"):
            try:
                frames.append(pd.read_csv(path, skiprows=1, encoding=encoding, usecols=[0, 1, 2]))
                break
            except UnicodeDecodeError:
                continue
    df = pd.concat(frames, ignore_index=True)
    df.columns = ["date", "time", "demand_mw"]
    df["datetime"] = pd.to_datetime(df["date"] + " " + df["time"], format="%Y/%m/%d %H:%M")
    hourly = df.set_index("datetime")["demand_mw"].resample("h").mean()
    return hourly.to_frame()


def read_jma():
    path = next((RAW_DIR / "jma").glob("tokyo_hourly_*.csv"))
    df = pd.read_csv(path, encoding="cp932", skiprows=5, header=None)
    # 列の並び: 日時, 気温, 品質, 均質, 降水量, 現象なし, 品質, 均質, 日照, 現象なし, 品質, 均質, 湿度, 品質, 均質
    df = df[[0, 1, 2, 4, 6, 8, 10, 12, 13]]
    df.columns = ["datetime", "temp", "temp_q", "precip", "precip_q", "sunshine", "sunshine_q",
                  "humidity", "humidity_q"]
    # 品質情報 1 は「資料なし」。値を欠損にしておき、後で前後から補う
    for col in ["temp", "precip", "sunshine", "humidity"]:
        df.loc[df[f"{col}_q"] == 1, col] = np.nan
    df["datetime"] = pd.to_datetime(df["datetime"], format="%Y/%m/%d %H:%M:%S") - pd.Timedelta(hours=1)
    weather = df.set_index("datetime")[["temp", "precip", "sunshine", "humidity"]]
    return weather.interpolate(limit=3)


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
    demand = df["demand_mw"]
    df["lag_24h"] = demand.shift(24)    # 前日の同じ時刻
    df["lag_48h"] = demand.shift(48)    # 2日前の同じ時刻
    df["lag_168h"] = demand.shift(168)  # 1週間前の同じ時刻
    daily = demand.groupby(df.index.normalize()).agg(["mean", "max"])
    prev = daily.shift(1).reindex(df.index.normalize())
    df["prev_day_mean"] = prev["mean"].to_numpy()
    df["prev_day_max"] = prev["max"].to_numpy()
    return df


def main():
    demand = read_tepco()
    weather = read_jma()
    df = demand.join(weather, how="inner")
    df = add_calendar_features(df)
    df = add_weather_features(df)
    df = add_lag_features(df)

    before = len(df)
    df = df.dropna()  # 最初の1週間は1週間前の値がないので落とす
    df.index.name = "datetime"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_PATH)
    print(f"{len(df)} 行（{before - len(df)} 行を除外）, {df.index.min()} 〜 {df.index.max()}")
    print(f"列: {list(df.columns)}")


if __name__ == "__main__":
    main()
