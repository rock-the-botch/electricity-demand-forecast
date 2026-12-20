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
import numpy as np
import pandas as pd

from config import DATASET_PATH, PROCESSED_DIR, RAW_DIR
from features import build_features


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


def main():
    demand = read_tepco()
    weather = read_jma()
    df = build_features(demand.join(weather, how="inner"))

    before = len(df)
    df = df.dropna()  # 最初の1週間は1週間前の値がないので落とす
    df.index.name = "datetime"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_PATH)
    print(f"{len(df)} 行（{before - len(df)} 行を除外）, {df.index.min()} 〜 {df.index.max()}")
    print(f"列: {list(df.columns)}")


if __name__ == "__main__":
    main()
