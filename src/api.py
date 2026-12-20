"""翌日1日分（24時間）の電力需要を返す予測API。

  起動: uvicorn api:app --app-dir src
  使い方は README の「予測API」を参照。

  受け取るもの
    date            予測したい日
    past_demand_mw  その日の前7日間の需要実績（1時間ごと、168個。7日前の0時台から前日の23時台まで）
    weather         その日の気象予報（1時間ごと、24個。気温・降水量・日照時間・湿度）
"""
from datetime import date as Date

import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from config import MODEL_PATH
from features import ALL_FEATURES, TARGET, build_features

HISTORY_HOURS = 24 * 7


class HourlyWeather(BaseModel):
    temp: float = Field(description="気温（℃）")
    precip: float = Field(ge=0, description="降水量（mm/時）")
    sunshine: float = Field(ge=0, le=1, description="日照時間（時間）")
    humidity: float = Field(ge=0, le=100, description="相対湿度（%）")


class PredictRequest(BaseModel):
    date: Date = Field(description="予測したい日")
    past_demand_mw: list[float] = Field(
        min_length=HISTORY_HOURS, max_length=HISTORY_HOURS,
        description="前7日間の需要実績（MW）。7日前の0時台から前日の23時台まで、1時間ごとに168個")
    weather: list[HourlyWeather] = Field(
        min_length=24, max_length=24, description="予測したい日の気象。0時台から23時台まで24個")


class HourlyPrediction(BaseModel):
    datetime: str
    demand_mw: float


class PredictResponse(BaseModel):
    date: Date
    predictions: list[HourlyPrediction]
    daily_max_mw: float
    daily_mean_mw: float


app = FastAPI(title="東京電力エリア 電力需要予測API",
              description="前日24時の時点で、翌日1日分の1時間ごとの需要（MW）を予測する。")
model = lgb.Booster(model_file=MODEL_PATH)


def make_features(req: PredictRequest) -> pd.DataFrame:
    """リクエストを、学習のときと同じ関数で特徴量の表にする。"""
    day = pd.Timestamp(req.date)
    index = pd.date_range(day - pd.Timedelta(days=7), day + pd.Timedelta(hours=23), freq="h")
    df = pd.DataFrame(index=index)
    # 予測したい日の需要は分からないので空欄。過去の需要は「24時間以上前」しか使わないので問題ない
    df[TARGET] = req.past_demand_mw + [float("nan")] * 24
    weather = pd.DataFrame([w.model_dump() for w in req.weather], index=index[-24:])
    df = df.join(weather)
    return build_features(df).loc[day:, ALL_FEATURES]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    X = make_features(req)
    pred = model.predict(X)
    return PredictResponse(
        date=req.date,
        predictions=[HourlyPrediction(datetime=t.strftime("%Y-%m-%dT%H:%M"), demand_mw=round(float(p), 1))
                     for t, p in zip(X.index, pred)],
        daily_max_mw=round(float(pred.max()), 1),
        daily_mean_mw=round(float(pred.mean()), 1),
    )
