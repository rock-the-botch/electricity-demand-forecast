import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app, make_features, PredictRequest
from common import ALL_FEATURES, load_dataset
from config import ROOT

client = TestClient(app)
EXAMPLE = json.loads((ROOT / "examples" / "predict_request.json").read_text(encoding="utf-8"))


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_24_hours():
    res = client.post("/predict", json=EXAMPLE)
    assert res.status_code == 200
    body = res.json()
    assert len(body["predictions"]) == 24
    assert body["predictions"][0]["datetime"] == "2026-11-30T00:00"
    assert body["predictions"][-1]["datetime"] == "2026-11-30T23:00"
    assert 15_000 < body["daily_mean_mw"] < 60_000


@pytest.mark.parametrize("date", ["2026-11-30", "2026-08-06", "2026-01-01", "2025-05-04"])
def test_features_match_training_data(date):
    """API が作る特徴量が、学習に使ったデータセットの特徴量と一致すること。"""
    df = load_dataset()
    day = pd.Timestamp(date)
    req = PredictRequest(
        date=date,
        past_demand_mw=df.loc[day - pd.Timedelta(days=7):day - pd.Timedelta(hours=1), "demand_mw"].tolist(),
        weather=df.loc[day:day + pd.Timedelta(hours=23), ["temp", "precip", "sunshine", "humidity"]]
        .to_dict(orient="records"),
    )
    expected = df.loc[day:day + pd.Timedelta(hours=23), ALL_FEATURES]
    pd.testing.assert_frame_equal(make_features(req), expected, check_dtype=False, check_freq=False,
                                  check_names=False)


def test_rejects_short_history():
    bad = {**EXAMPLE, "past_demand_mw": EXAMPLE["past_demand_mw"][:100]}
    assert client.post("/predict", json=bad).status_code == 422


def test_rejects_impossible_humidity():
    weather = [dict(w) for w in EXAMPLE["weather"]]
    weather[0]["humidity"] = 150
    assert client.post("/predict", json={**EXAMPLE, "weather": weather}).status_code == 422
