from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from faang_utils import IMAGES_DIR, STOCK_COLORS, build_close_price_pivot, build_daily_return_pivot, load_processed_dataset


TREND_CHART_PATH = IMAGES_DIR / "faang_normalized_close_trend.png"
HEATMAP_PATH = IMAGES_DIR / "faang_correlation_heatmap.png"


def plot_normalized_close_trend(close_pivot):
    normalized = close_pivot.copy()
    for column in normalized.columns:
        series = normalized[column].dropna()
        if not series.empty:
            normalized[column] = normalized[column] / series.iloc[0] * 100

    fig, ax = plt.subplots(figsize=(13, 7))
    for stock in normalized.columns:
        ax.plot(
            normalized.index,
            normalized[stock],
            label=stock,
            linewidth=2,
            color=STOCK_COLORS.get(stock),
        )

    ax.set_title("FAANG Historical Price Trend (Normalized to 100)", fontsize=14, pad=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized Close Price")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(TREND_CHART_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(correlation_matrix):
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(correlation_matrix.values, cmap="RdYlBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation_matrix.columns)))
    ax.set_xticklabels(correlation_matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(correlation_matrix.index)))
    ax.set_yticklabels(correlation_matrix.index)
    ax.set_title("FAANG Daily Return Correlation Heatmap", fontsize=13, pad=12)

    for row_index, row_name in enumerate(correlation_matrix.index):
        for column_index, column_name in enumerate(correlation_matrix.columns):
            value = correlation_matrix.loc[row_name, column_name]
            text_color = "white" if abs(value) > 0.5 else "black"
            ax.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
            )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Correlation")
    fig.tight_layout()
    fig.savefig(HEATMAP_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_candlestick_for_stock(stock_dataframe, output_path: Path, lookback_days: int = 60):
    stock_dataframe = stock_dataframe.sort_values("Date").tail(lookback_days).copy()
    stock_dataframe["Date_Num"] = mdates.date2num(stock_dataframe["Date"])

    fig, ax = plt.subplots(figsize=(12, 5))
    candle_width = 0.6

    for _, row in stock_dataframe.iterrows():
        color = "#2ca02c" if row["Close"] >= row["Open"] else "#d62728"
        ax.plot([row["Date_Num"], row["Date_Num"]], [row["Low"], row["High"]], color=color, linewidth=1.1)

        lower = min(row["Open"], row["Close"])
        height = abs(row["Close"] - row["Open"])
        if height == 0:
            height = 0.001

        candle = Rectangle(
            (row["Date_Num"] - candle_width / 2, lower),
            candle_width,
            height,
            facecolor=color,
            edgecolor=color,
            alpha=0.85,
        )
        ax.add_patch(candle)

    stock_name = stock_dataframe["Stock"].iloc[0]
    ax.set_title(f"{stock_name} Candlestick Chart (Last {lookback_days} Trading Days)", fontsize=13, pad=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.grid(alpha=0.2)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    dataframe = load_processed_dataset()
    close_pivot = build_close_price_pivot(dataframe)
    return_pivot = build_daily_return_pivot(dataframe)
    correlation_matrix = return_pivot.corr()

    plot_normalized_close_trend(close_pivot)
    plot_correlation_heatmap(correlation_matrix)

    for stock, stock_dataframe in dataframe.groupby("Stock"):
        output_path = IMAGES_DIR / f"candlestick_{stock.lower()}.png"
        plot_candlestick_for_stock(stock_dataframe, output_path)

    print("Visualisasi selesai.")
    print(f"Trend chart: {Path(TREND_CHART_PATH)}")
    print(f"Heatmap: {Path(HEATMAP_PATH)}")
    print(f"Candlestick charts: {Path(IMAGES_DIR)}")


if __name__ == "__main__":
    main()
