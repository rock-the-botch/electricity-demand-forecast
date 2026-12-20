"""5つのモデルを同じ条件で学習・評価して比べる。

  どのモデルも「学習＋検証期間」で学習し、「テスト期間（2025/12〜2026/11）」で採点する。

  出力
    output/tables/model_comparison.csv  モデルごとの MAE・RMSE・MAPE と学習時間
    output/figures/model_comparison.png MAE の比較
    output/figures/forecast_examples.png 実績と予測を重ねた例（夏のピーク週・年末年始）
    data/processed/test_predictions.csv  テスト期間の予測値（06 の誤差分析で使う）
"""
import json
import time

import lightgbm as lgb
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (ALL_FEATURES, BLUE, ORANGE, TARGET, TEXT, TEXT_SUB, comma_axis, evaluate,
                    load_dataset, setup_plot, split)
from config import BEST_PARAMS_PATH, FIGURE_DIR, PROCESSED_DIR, SEED, TABLE_DIR

CATEGORICAL = ["hour", "dayofweek", "month"]


class WeekAgo:
    """1週間前の同じ時刻の需要をそのまま予測値にする（学習しない、最低ラインの比較相手）。"""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["lag_168h"].to_numpy()


def ridge():
    # 時刻・曜日・月は「大小」ではなく「種類」なので、0/1 の列に分けて渡す
    numeric = [c for c in ALL_FEATURES if c not in CATEGORICAL]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), numeric),
    ])
    return make_pipeline(prep, Ridge(alpha=1.0))


def build_models():
    best_params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    return {
        "1週間前の値": WeekAgo(),
        "線形回帰（Ridge）": ridge(),
        "ランダムフォレスト": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=SEED),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=500, learning_rate=0.05, random_state=SEED, verbose=-1),
        "LightGBM＋Optuna": lgb.LGBMRegressor(random_state=SEED, verbose=-1, **best_params),
    }


def plot_comparison(table):
    table = table.sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bars = ax.barh(table.index, table["MAE"], color=BLUE, height=0.55)
    for bar, mae, mape in zip(bars, table["MAE"], table["MAPE(%)"]):
        ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2,
                f"{mae:,.0f} MW（{mape:.1f}%）", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(0, table["MAE"].max() * 1.3)
    ax.set_xlabel("MAE（MW）  ※小さいほど良い。かっこ内は MAPE")
    ax.grid(axis="y", visible=False)
    comma_axis(ax, "x")
    ax.set_title("モデル別の予測誤差（テスト期間 2025/12〜2026/11）")
    fig.savefig(FIGURE_DIR / "model_comparison.png")
    plt.close(fig)


def plot_examples(pred):
    peak_day = pred[TARGET].idxmax().normalize()
    windows = [
        ("夏の最大需要の週（2026年7月）", peak_day - pd.Timedelta(days=3), peak_day + pd.Timedelta(days=4)),
        ("年末年始（2025/12/27〜2026/1/5）", pd.Timestamp("2025-12-27"), pd.Timestamp("2026-01-06")),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4))
    for ax, (title, start, end) in zip(axes, windows):
        part = pred.loc[start:end - pd.Timedelta(hours=1)]
        ax.plot(part.index, part[TARGET], color="#9c9c9c", lw=2.4, label="実績")
        ax.plot(part.index, part["線形回帰（Ridge）"], color=ORANGE, lw=1.6, label="線形回帰（Ridge）")
        ax.plot(part.index, part["LightGBM＋Optuna"], color=BLUE, lw=1.6, label="LightGBM＋Optuna")
        ax.set_title(title)
        ax.set_ylabel("需要（MW）")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        comma_axis(ax)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "forecast_examples.png")
    plt.close(fig)


def main():
    setup_plot()
    train, valid, test = split(load_dataset())
    train_full = pd.concat([train, valid])
    X_train, y_train = train_full[ALL_FEATURES], train_full[TARGET]
    X_test, y_test = test[ALL_FEATURES], test[TARGET]

    rows, pred = {}, test[[TARGET]].copy()
    for name, model in build_models().items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        pred[name] = model.predict(X_test)
        rows[name] = evaluate(y_test, pred[name]) | {"学習時間(秒)": elapsed}
        print(f"{name:<18} MAE {rows[name]['MAE']:7.0f}  MAPE {rows[name]['MAPE(%)']:.2f}%")

    table = pd.DataFrame(rows).T
    table.index.name = "モデル"
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    table.round(2).to_csv(TABLE_DIR / "model_comparison.csv", encoding="utf-8-sig")
    pred.to_csv(PROCESSED_DIR / "test_predictions.csv")
    plot_comparison(table)
    plot_examples(pred)


if __name__ == "__main__":
    main()
