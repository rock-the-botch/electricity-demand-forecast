"""特徴量のグループを出し入れして、それぞれがどれだけ精度に効いているかを確かめる。

  モデルは 03 で調整した LightGBM に固定し、使う特徴量だけを変える。
  学習は「学習＋検証期間」、採点は「テスト期間」（04 と同じ条件）。

  出力
    output/tables/feature_ablation.csv
    output/figures/feature_ablation.png
"""
import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd

from common import (BLUE, CALENDAR_FEATURES, LAG_FEATURES, TARGET, TEXT, WEATHER_FEATURES,
                    comma_axis, evaluate, load_dataset, setup_plot, split)
from config import BEST_PARAMS_PATH, FIGURE_DIR, SEED, TABLE_DIR

FEATURE_SETS = {
    "カレンダーのみ": CALENDAR_FEATURES,
    "カレンダー＋過去の需要": CALENDAR_FEATURES + LAG_FEATURES,
    "カレンダー＋気象": CALENDAR_FEATURES + WEATHER_FEATURES,
    "すべて": CALENDAR_FEATURES + WEATHER_FEATURES + LAG_FEATURES,
}


def plot(table):
    table = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    bars = ax.barh(table.index, table["MAE"], color=BLUE, height=0.55)
    for bar, mae, mape in zip(bars, table["MAE"], table["MAPE(%)"]):
        ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2,
                f"{mae:,.0f} MW（{mape:.1f}%）", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(0, table["MAE"].max() * 1.3)
    ax.set_xlabel("MAE（MW）  ※小さいほど良い。かっこ内は MAPE")
    ax.grid(axis="y", visible=False)
    comma_axis(ax, "x")
    ax.set_title("使う特徴量による誤差の違い（LightGBM＋Optuna）")
    fig.savefig(FIGURE_DIR / "feature_ablation.png")
    plt.close(fig)


def main():
    setup_plot()
    best_params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    train, valid, test = split(load_dataset())
    train_full = pd.concat([train, valid])

    rows = {}
    for name, features in FEATURE_SETS.items():
        model = lgb.LGBMRegressor(random_state=SEED, verbose=-1, **best_params)
        model.fit(train_full[features], train_full[TARGET])
        rows[name] = evaluate(test[TARGET], model.predict(test[features])) | {"特徴量の数": len(features)}
        print(f"{name:<14} MAE {rows[name]['MAE']:7.0f}  MAPE {rows[name]['MAPE(%)']:.2f}%")

    table = pd.DataFrame(rows).T
    table.index.name = "特徴量"
    table.round(2).to_csv(TABLE_DIR / "feature_ablation.csv", encoding="utf-8-sig")
    plot(table)


if __name__ == "__main__":
    main()
