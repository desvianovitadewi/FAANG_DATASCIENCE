from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_DIR.parent
RAW_DATA_DIR = WORKSPACE_DIR / "archive"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
IMAGES_DIR = PROJECT_DIR / "images"
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"

PROCESSED_DATA_PATH = PROCESSED_DIR / "cleaned_faang_all.csv"
CLEANING_SUMMARY_PATH = RESULTS_DIR / "cleaning_summary.csv"
OUTLIER_SUMMARY_PATH = RESULTS_DIR / "close_outlier_summary.csv"

STOCK_FILES = {
    "Amazon": "Amazon.csv",
    "Apple": "Apple.csv",
    "Facebook": "Facebook.csv",
    "Google": "Google.csv",
    "Netflix": "Netflix.csv",
}

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]
NUMERIC_COLUMNS = PRICE_COLUMNS + ["Volume"]
STOCK_COLORS = {
    "Amazon": "#ff9900",
    "Apple": "#808080",
    "Facebook": "#1877f2",
    "Google": "#34a853",
    "Netflix": "#e50914",
}


def ensure_directories() -> None:
    for directory in (PROCESSED_DIR, IMAGES_DIR, RESULTS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def iqr_bounds(series: pd.Series, multiplier: float = 1.5) -> tuple[float, float]:
    clean_series = series.dropna()
    q1 = clean_series.quantile(0.25)
    q3 = clean_series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - multiplier * iqr), float(q3 + multiplier * iqr)


def _safe_numeric_frame(dataframe: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    converted = dataframe.copy()
    for column in columns:
        converted[column] = pd.to_numeric(converted[column], errors="coerce")
    return converted


def load_stock_dataframe(stock_name: str, filename: str) -> tuple[pd.DataFrame, dict[str, object]]:
    file_path = RAW_DATA_DIR / filename
    dataframe = pd.read_csv(file_path)
    dataframe["Date"] = pd.to_datetime(dataframe["Date"], errors="coerce")
    dataframe = _safe_numeric_frame(dataframe, NUMERIC_COLUMNS)
    dataframe = dataframe.sort_values("Date")

    initial_rows = len(dataframe)
    duplicate_dates = int(dataframe["Date"].duplicated().sum())
    missing_before_fill = int(dataframe[NUMERIC_COLUMNS].isna().sum().sum())

    dataframe = dataframe.dropna(subset=["Date"]).drop_duplicates(subset=["Date"], keep="last")
    dataframe[NUMERIC_COLUMNS] = dataframe[NUMERIC_COLUMNS].ffill().bfill()
    dataframe["Volume"] = dataframe["Volume"].round().astype("int64")
    dataframe["Stock"] = stock_name

    lower_bound, upper_bound = iqr_bounds(dataframe["Close"])
    dataframe["Close_Outlier"] = (
        (dataframe["Close"] < lower_bound) | (dataframe["Close"] > upper_bound)
    ).astype(int)

    summary = {
        "Stock": stock_name,
        "Rows": len(dataframe),
        "Initial_Rows": initial_rows,
        "Duplicate_Dates_Removed": duplicate_dates,
        "Missing_Values_Before_Fill": missing_before_fill,
        "Missing_Values_After_Fill": int(dataframe[NUMERIC_COLUMNS].isna().sum().sum()),
        "Date_Min": dataframe["Date"].min().date().isoformat(),
        "Date_Max": dataframe["Date"].max().date().isoformat(),
        "Close_Outlier_Count": int(dataframe["Close_Outlier"].sum()),
        "Close_Outlier_Lower_Bound": lower_bound,
        "Close_Outlier_Upper_Bound": upper_bound,
    }
    return dataframe, summary


def load_and_clean_all_stocks() -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_directories()
    cleaned_frames = []
    summaries = []

    for stock_name, filename in STOCK_FILES.items():
        dataframe, summary = load_stock_dataframe(stock_name, filename)
        cleaned_frames.append(dataframe)
        summaries.append(summary)

    cleaned_all = (
        pd.concat(cleaned_frames, ignore_index=True)
        .sort_values(["Stock", "Date"])
        .reset_index(drop=True)
    )
    summary_frame = pd.DataFrame(summaries)
    return cleaned_all, summary_frame


def save_cleaned_outputs(dataframe: pd.DataFrame, summary_frame: pd.DataFrame) -> None:
    ensure_directories()
    dataframe.to_csv(PROCESSED_DATA_PATH, index=False)
    summary_frame.to_csv(CLEANING_SUMMARY_PATH, index=False)

    outlier_summary = summary_frame[
        [
            "Stock",
            "Close_Outlier_Count",
            "Close_Outlier_Lower_Bound",
            "Close_Outlier_Upper_Bound",
        ]
    ]
    outlier_summary.to_csv(OUTLIER_SUMMARY_PATH, index=False)


def load_processed_dataset(force_refresh: bool = False) -> pd.DataFrame:
    if force_refresh or not PROCESSED_DATA_PATH.exists():
        dataframe, summary_frame = load_and_clean_all_stocks()
        save_cleaned_outputs(dataframe, summary_frame)
        return dataframe

    dataframe = pd.read_csv(PROCESSED_DATA_PATH, parse_dates=["Date"])
    return dataframe


def build_close_price_pivot(dataframe: pd.DataFrame) -> pd.DataFrame:
    pivot = dataframe.pivot_table(index="Date", columns="Stock", values="Close", aggfunc="last")
    return pivot.sort_index()


def build_daily_return_pivot(dataframe: pd.DataFrame) -> pd.DataFrame:
    close_pivot = build_close_price_pivot(dataframe)
    returns = close_pivot.pct_change(fill_method=None).dropna(how="all")
    return returns
