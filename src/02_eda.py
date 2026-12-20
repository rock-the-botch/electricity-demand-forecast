"""データの傾向を図にする（output/figures/eda_*.png）。

  eda_timeseries.png    日平均の需要の推移と、学習・検証・テスト期間
  eda_temp_vs_demand.png 日平均気温と日平均需要の関係（平日・休日別）
  eda_daily_profile.png  1日の中の需要の形（季節別・平日/休日別）
"""
import matplotlib.pyplot as plt
import pandas as pd

from common import (AQUA, BLUE, ORANGE, TARGET, TEXT_SUB, comma_axis, load_dataset, setup_plot,
                    spread_labels)
from config import FIGURE_DIR, TEST_START, TRAIN_END, VALID_START

SEASONS = {12: "冬（12〜2月）", 1: "冬（12〜2月）", 2: "冬（12〜2月）",
           7: "夏（7〜9月）", 8: "夏（7〜9月）", 9: "夏（7〜9月）"}


def plot_timeseries(df):
    daily = df[TARGET].resample("D").mean()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(daily.index, daily.values, color=BLUE, lw=1.2)
    spans = [(daily.index.min(), pd.Timestamp(TRAIN_END), "学習"),
             (pd.Timestamp(VALID_START), pd.Timestamp(TEST_START), "検証"),
             (pd.Timestamp(TEST_START), daily.index.max(), "テスト")]
    for i, (start, end, label) in enumerate(spans):
        if i % 2 == 1:
            ax.axvspan(start, end, color="#f2f2f2", zorder=0)
        ax.text(start + (end - start) / 2, daily.max() * 1.02, label, ha="center", color=TEXT_SUB)
    ax.set_ylim(daily.min() * 0.9, daily.max() * 1.08)
    ax.set_ylabel("日平均の需要（MW）")
    comma_axis(ax)
    ax.set_title("東京電力エリアの電力需要（日平均）")
    fig.savefig(FIGURE_DIR / "eda_timeseries.png")
    plt.close(fig)


def plot_temp_vs_demand(df):
    daily = df.resample("D").agg({TARGET: "mean", "temp": "mean", "is_offday": "max"})
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for flag, label, color in [(0, "平日", BLUE), (1, "休日（土日・祝日・年末年始）", ORANGE)]:
        part = daily[daily["is_offday"] == flag]
        ax.scatter(part["temp"], part[TARGET], s=14, color=color, alpha=0.7, label=label,
                   edgecolor="white", linewidth=0.4)
    ax.set_xlabel("日平均気温（℃）")
    ax.set_ylabel("日平均の需要（MW）")
    comma_axis(ax)
    ax.set_title("気温と需要は「V字」の関係")
    ax.legend(loc="upper center")
    fig.savefig(FIGURE_DIR / "eda_temp_vs_demand.png")
    plt.close(fig)


def plot_daily_profile(df):
    df = df.assign(season=df.index.month.map(lambda m: SEASONS.get(m, "春・秋")))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (flag, title) in zip(axes, [(0, "平日"), (1, "休日")]):
        part = df[df["is_offday"] == flag]
        seasons = [("夏（7〜9月）", ORANGE), ("冬（12〜2月）", BLUE), ("春・秋", AQUA)]
        profiles = [part[part["season"] == s].groupby("hour")[TARGET].mean() for s, _ in seasons]
        label_y = spread_labels([p.iloc[-1] for p in profiles], min_gap=1300)
        for (season, color), profile, y in zip(seasons, profiles, label_y):
            ax.plot(profile.index, profile.values, color=color, lw=2)
            ax.text(23.4, y, season, color=TEXT_SUB, va="center", fontsize=9)
        ax.set_title(f"1日の需要の形（{title}）")
        ax.set_xlabel("時刻")
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(0, 28)
    axes[0].set_ylabel("平均の需要（MW）")
    comma_axis(axes[0])
    fig.savefig(FIGURE_DIR / "eda_daily_profile.png")
    plt.close(fig)


def main():
    setup_plot()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    plot_timeseries(df)
    plot_temp_vs_demand(df)
    plot_daily_profile(df)

    daily = df.resample("D").agg({TARGET: "mean", "temp": "mean"})
    peak = df[TARGET].idxmax()
    print(f"最大需要: {df[TARGET].max():.0f} MW（{peak}, 気温 {df.loc[peak, 'temp']}℃）")
    print(f"日平均需要が最も低い日: {daily[TARGET].idxmin().date()}（{daily[TARGET].min():.0f} MW）")


if __name__ == "__main__":
    main()
