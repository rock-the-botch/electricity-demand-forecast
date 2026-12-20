"""予測API用のモデルを、手元にある全期間（2024/2〜2026/11）で学習し直して保存する。

  03 で決めたハイパーパラメータを使う。評価はテスト期間で済んでいるので、
  運用では最新のデータまで含めて学習したほうが良い。

  出力
    models/lightgbm.txt            学習済みモデル（api.py が読み込む）
    examples/predict_request.json  API に送るリクエストの例（2026/11/30 の予測）
"""
import json

import lightgbm as lgb
import pandas as pd

from common import ALL_FEATURES, TARGET, load_dataset
from config import BEST_PARAMS_PATH, MODEL_DIR, MODEL_PATH, ROOT, SEED

EXAMPLE_DATE = "2026-11-30"


def make_example_request(df, date):
    """予測したい日の前7日間の需要と、その日の気象から、API のリクエストを作る。"""
    day = pd.Timestamp(date)
    history = df.loc[day - pd.Timedelta(days=7):day - pd.Timedelta(hours=1), TARGET]
    weather = df.loc[day:day + pd.Timedelta(hours=23), ["temp", "precip", "sunshine", "humidity"]]
    return {
        "date": date,
        "past_demand_mw": history.round(1).tolist(),
        "weather": weather.to_dict(orient="records"),
    }


def main():
    df = load_dataset()
    params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    model = lgb.LGBMRegressor(random_state=SEED, verbose=-1, **params)
    model.fit(df[ALL_FEATURES], df[TARGET])

    MODEL_DIR.mkdir(exist_ok=True)
    model.booster_.save_model(MODEL_PATH)
    print(f"{len(df)} 行で学習し、{MODEL_PATH.relative_to(ROOT)} に保存")

    example_path = ROOT / "examples" / "predict_request.json"
    example_path.parent.mkdir(exist_ok=True)
    example = make_example_request(df, EXAMPLE_DATE)
    example_path.write_text(json.dumps(example, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{example_path.relative_to(ROOT)} に {EXAMPLE_DATE} のリクエスト例を保存")


if __name__ == "__main__":
    main()
