from __future__ import annotations

from pathlib import Path

import pandas as pd

from faang_utils import RESULTS_DIR, build_close_price_pivot, build_daily_return_pivot, load_processed_dataset


DESCRIPTIVE_STATS_PATH = RESULTS_DIR / "descriptive_statistics_close.csv"
CLOSE_CORRELATION_PATH = RESULTS_DIR / "correlation_close_levels.csv"
RETURN_CORRELATION_PATH = RESULTS_DIR / "correlation_daily_returns.csv"
INSIGHT_PATH = RESULTS_DIR / "statistical_insights.txt"


def build_descriptive_statistics(dataframe: pd.DataFrame) -> pd.DataFrame:
    stats = (
        dataframe.groupby("Stock")["Close"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .rename(
            columns={
                "count": "Observation_Count",
                "mean": "Mean_Close",
                "median": "Median_Close",
                "std": "Std_Close",
                "min": "Min_Close",
                "max": "Max_Close",
            }
        )
        .round(4)
    )
    return stats.reset_index()


def write_statistical_insights(
    descriptive_stats: pd.DataFrame,
    close_correlation: pd.DataFrame,
    return_correlation: pd.DataFrame,
) -> None:
    top_mean = descriptive_stats.sort_values("Mean_Close", ascending=False).iloc[0]
    top_volatility = descriptive_stats.sort_values("Std_Close", ascending=False).iloc[0]

    upper_triangle = return_correlation.where(
        pd.DataFrame(
            [[column_index < row_index for column_index in range(len(return_correlation.columns))]
             for row_index in range(len(return_correlation.index))],
            index=return_correlation.index,
            columns=return_correlation.columns,
        )
    )
    strongest_pairs = upper_triangle.stack().sort_values(ascending=False)
    stock_a, stock_b = strongest_pairs.index[0]
    strongest_pair = strongest_pairs.iloc[0]

    lines = [
        "Ringkasan Statistik FAANG",
        f"- Rata-rata harga penutupan tertinggi: {top_mean['Stock']} ({top_mean['Mean_Close']:.2f})",
        f"- Volatilitas harga tertinggi (std): {top_volatility['Stock']} ({top_volatility['Std_Close']:.2f})",
        (
            "- Korelasi return harian terkuat: "
            f"{stock_a} dan {stock_b} ({strongest_pair:.3f})"
        ),
        (
            "- Korelasi level harga diagonal utama bernilai 1.00, "
            "sedangkan pasangan lain dapat dilihat pada file korelasi."
        ),
    ]
    INSIGHT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    dataframe = load_processed_dataset()
    descriptive_stats = build_descriptive_statistics(dataframe)
    close_pivot = build_close_price_pivot(dataframe)
    return_pivot = build_daily_return_pivot(dataframe)

    close_correlation = close_pivot.corr().round(4)
    return_correlation = return_pivot.corr().round(4)

    descriptive_stats.to_csv(DESCRIPTIVE_STATS_PATH, index=False)
    close_correlation.to_csv(CLOSE_CORRELATION_PATH)
    return_correlation.to_csv(RETURN_CORRELATION_PATH)
    write_statistical_insights(descriptive_stats, close_correlation, return_correlation)

    print("Analisis statistik selesai.")
    print(f"Descriptive statistics: {Path(DESCRIPTIVE_STATS_PATH)}")
    print(f"Close correlation: {Path(CLOSE_CORRELATION_PATH)}")
    print(f"Return correlation: {Path(RETURN_CORRELATION_PATH)}")
    print(f"Insights: {Path(INSIGHT_PATH)}")


if __name__ == "__main__":
    main()
