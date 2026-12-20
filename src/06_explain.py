"""最も良かったモデル（LightGBM＋Optuna）について、「なぜそう予測したか」と「どこで外すか」を調べる。

  出力
    output/figures/shap_summary.png    特徴量ごとの影響の大きさと向き（SHAP）
    output/figures/shap_temp.png       気温が予測をどう動かしたか
    output/figures/error_by_month.png  月別の誤差
    output/tables/error_by_daytype.csv 平日・休日・祝日などの種類別の誤差
    output/tables/worst_days.csv       誤差が大きかった日
"""
import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from common import (ALL_FEATURES, BLUE, TARGET, TEXT, comma_axis, load_dataset, setup_plot, split)
from config import BEST_PARAMS_PATH, FIGURE_DIR, PROCESSED_DIR, SEED, TABLE_DIR

BEST = "LightGBM＋Optuna"
FEATURE_LABELS = {
    "hour": "時刻", "dayofweek": "曜日", "month": "月", "hour_sin": "時刻(sin)", "hour_cos": "時刻(cos)",
    "doy_sin": "季節(sin)", "doy_cos": "季節(cos)", "is_offday": "休日か", "is_holiday": "祝日か",
    "prev_day_offday": "前日が休日か", "temp": "気温", "precip": "降水量", "sunshine": "日照時間",
    "humidity": "湿度", "cooling_degree": "22℃を超えた分", "heating_degree": "16℃を下回った分",
    "discomfort_index": "不快指数", "temp_day_max": "その日の最高気温", "temp_day_mean": "その日の平均気温",
    "lag_24h": "前日同時刻の需要", "lag_48h": "2日前同時刻の需要", "lag_168h": "1週間前同時刻の需要",
    "prev_day_mean": "前日の平均需要", "prev_day_max": "前日の最大需要",
}


def explain(model, X):
    sample = X.sample(3000, random_state=SEED)
    values = shap.TreeExplainer(model).shap_values(sample)
    named = sample.rename(columns=FEATURE_LABELS)

    shap.summary_plot(values, named, max_display=12, show=False, plot_size=(8, 5.5))
    fig = plt.gcf()
    fig.axes[0].set_title("どの特徴量が予測を動かしたか（SHAP）", loc="left")
    fig.axes[0].set_xlabel("予測への影響（MW）  右に行くほど需要を高く予測")
    colorbar = fig.axes[-1]
    colorbar.set_yticks(colorbar.get_yticks(), ["小", "大"])
    colorbar.set_ylabel("特徴量の値")
    fig.savefig(FIGURE_DIR / "shap_summary.png")
    plt.close(fig)

    temp_idx = list(sample.columns).index("temp")
    total_temp = values[:, temp_idx] + sum(
        values[:, list(sample.columns).index(c)]
        for c in ["cooling_degree", "heating_degree", "discomfort_index", "temp_day_max", "temp_day_mean"])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter(sample["temp"], total_temp, s=8, color=BLUE, alpha=0.5, edgecolor="none")
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set_xlabel("気温（℃）")
    ax.set_ylabel("気温関連の特徴量による影響の合計（MW）")
    comma_axis(ax)
    ax.set_title("気温が予測をどう動かしたか")
    fig.savefig(FIGURE_DIR / "shap_temp.png")
    plt.close(fig)

    importance = pd.Series(np.abs(values).mean(axis=0), index=sample.columns).sort_values(ascending=False)
    return importance


def day_type(index, data):
    labels = np.where(data["is_offday"] == 0, "平日", "土日")
    labels = np.where(data["is_holiday"] == 1, "祝日", labels)
    year_end = ((index.month == 12) & (index.day >= 29)) | ((index.month == 1) & (index.day <= 3))
    return pd.Series(np.where(year_end, "年末年始", labels), index=index)


def analyze_errors(pred, test):
    err = (pred[BEST] - pred[TARGET]).abs()
    pct = err / pred[TARGET] * 100

    monthly = err.groupby(err.index.to_period("M")).mean()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    labels = [f"{p.year % 100}/{p.month}" for p in monthly.index]
    ax.bar(labels, monthly.values, color=BLUE, width=0.6)
    for x, v in enumerate(monthly.values):
        ax.text(x, v + 10, f"{v:,.0f}", ha="center", color=TEXT, fontsize=8)
    ax.set_ylabel("MAE（MW）")
    ax.grid(axis="x", visible=False)
    comma_axis(ax)
    ax.set_title(f"月別の予測誤差（{BEST}、テスト期間）")
    fig.savefig(FIGURE_DIR / "error_by_month.png")
    plt.close(fig)

    types = day_type(test.index, test)
    by_type = pd.DataFrame({"MAE": err.groupby(types).mean(), "MAPE(%)": pct.groupby(types).mean(),
                            "日数": types.groupby(types).size() / 24})
    by_type = by_type.loc[["平日", "土日", "祝日", "年末年始"]]
    by_type.index.name = "日の種類"
    by_type.round(1).to_csv(TABLE_DIR / "error_by_daytype.csv", encoding="utf-8-sig")

    day = err.index.normalize()
    worst = pd.DataFrame({
        "MAE": err.groupby(day).mean(),
        "日平均気温": test["temp"].groupby(day).mean(),
        "日の種類": types.groupby(day).first(),
    }).sort_values("MAE", ascending=False).head(10)
    worst.index = worst.index.date
    worst.index.name = "日付"
    worst.round(1).to_csv(TABLE_DIR / "worst_days.csv", encoding="utf-8-sig")
    return by_type, worst


def main():
    setup_plot()
    best_params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    train, valid, test = split(load_dataset())
    train_full = pd.concat([train, valid])
    model = lgb.LGBMRegressor(random_state=SEED, verbose=-1, **best_params)
    model.fit(train_full[ALL_FEATURES], train_full[TARGET])

    importance = explain(model, test[ALL_FEATURES])
    print("SHAP の平均絶対値（上位8）:")
    print(importance.head(8).round(0).to_string())

    pred = pd.read_csv(PROCESSED_DIR / "test_predictions.csv", parse_dates=["datetime"], index_col="datetime")
    by_type, worst = analyze_errors(pred, test)
    print(by_type.round(1).to_string())
    print(worst.round(1).to_string())


if __name__ == "__main__":
    main()
