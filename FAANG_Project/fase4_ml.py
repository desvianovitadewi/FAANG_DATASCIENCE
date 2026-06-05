from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from faang_utils import MODELS_DIR, RESULTS_DIR, STOCK_COLORS, IMAGES_DIR, load_processed_dataset


METRICS_PATH = RESULTS_DIR / "ml_metrics.csv"
BEST_MODELS_PATH = RESULTS_DIR / "best_models.csv"
ML_SUMMARY_PATH = RESULTS_DIR / "ml_summary.txt"
FEATURE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Adj Close",
    "Volume",
    "Lag_1_Close",
    "Lag_5_Close",
    "Lag_10_Close",
    "Return_1D",
    "Return_5D",
    "MA_5",
    "MA_10",
    "Volatility_5",
    "High_Low_Spread",
    "Open_Close_Spread",
    "Day_Of_Week",
    "Month",
]


def get_model_path(stock_name: str, model_name: str) -> Path:
    return MODELS_DIR / f"{stock_name.lower()}_{model_name.lower()}.joblib"


def build_feature_frame(stock_dataframe: pd.DataFrame) -> pd.DataFrame:
    frame = stock_dataframe.sort_values("Date").copy()
    frame["Lag_1_Close"] = frame["Close"].shift(1)
    frame["Lag_5_Close"] = frame["Close"].shift(5)
    frame["Lag_10_Close"] = frame["Close"].shift(10)
    frame["Return_1D"] = frame["Close"].pct_change()
    frame["Return_5D"] = frame["Close"].pct_change(5)
    frame["MA_5"] = frame["Close"].rolling(window=5).mean()
    frame["MA_10"] = frame["Close"].rolling(window=10).mean()
    frame["Volatility_5"] = frame["Close"].rolling(window=5).std()
    frame["High_Low_Spread"] = frame["High"] - frame["Low"]
    frame["Open_Close_Spread"] = frame["Close"] - frame["Open"]
    frame["Day_Of_Week"] = frame["Date"].dt.dayofweek
    frame["Month"] = frame["Date"].dt.month
    frame["Target_Close_Next_Day"] = frame["Close"].shift(-1)
    return frame.dropna().reset_index(drop=True)


def evaluate_stock_models(stock_dataframe: pd.DataFrame) -> tuple[list[dict[str, object]], str]:
    stock_name = stock_dataframe["Stock"].iloc[0]
    feature_frame = build_feature_frame(stock_dataframe)

    split_index = int(len(feature_frame) * 0.8)
    train_frame = feature_frame.iloc[:split_index].copy()
    test_frame = feature_frame.iloc[split_index:].copy()

    x_train = train_frame[FEATURE_COLUMNS]
    y_train = train_frame["Target_Close_Next_Day"]
    x_test = test_frame[FEATURE_COLUMNS]
    y_test = test_frame["Target_Close_Next_Day"]

    model_registry = {
        "LinearRegression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    metrics = []
    prediction_frame = test_frame[["Date"]].copy()
    prediction_frame["Actual_Close"] = y_test.values

    for model_name, model in model_registry.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)

        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)

        metrics.append(
            {
                "Stock": stock_name,
                "Model": model_name,
                "Train_Size": len(train_frame),
                "Test_Size": len(test_frame),
                "RMSE": round(float(rmse), 4),
                "R2": round(float(r2), 4),
            }
        )

        prediction_frame[f"{model_name}_Prediction"] = predictions
        model_path = get_model_path(stock_name, model_name)
        joblib.dump(model, model_path)

    prediction_output = RESULTS_DIR / f"predictions_{stock_name.lower()}.csv"
    prediction_frame.to_csv(prediction_output, index=False)

    metric_frame = pd.DataFrame(metrics)
    best_model_name = metric_frame.sort_values(["RMSE", "R2"], ascending=[True, False]).iloc[0]["Model"]
    best_prediction_column = f"{best_model_name}_Prediction"

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(prediction_frame["Date"], prediction_frame["Actual_Close"], label="Actual", linewidth=2.2, color="#1f1f1f")
    ax.plot(
        prediction_frame["Date"],
        prediction_frame[best_prediction_column],
        label=f"Predicted ({best_model_name})",
        linewidth=2,
        color=STOCK_COLORS.get(stock_name, "#1f77b4"),
    )
    ax.set_title(f"{stock_name} Actual vs Predicted Close Price", fontsize=13, pad=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    figure_path = IMAGES_DIR / f"prediction_{stock_name.lower()}.png"
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return metrics, best_model_name


def main() -> None:
    dataframe = load_processed_dataset()

    all_metrics: list[dict[str, object]] = []
    best_models = []

    for stock, stock_dataframe in dataframe.groupby("Stock"):
        metrics, best_model_name = evaluate_stock_models(stock_dataframe)
        all_metrics.extend(metrics)
        best_models.append({"Stock": stock, "Best_Model": best_model_name})

    metrics_frame = pd.DataFrame(all_metrics).sort_values(["Stock", "RMSE", "R2"], ascending=[True, True, False])
    best_models_frame = pd.DataFrame(best_models).sort_values("Stock")

    metrics_frame.to_csv(METRICS_PATH, index=False)
    best_models_frame.to_csv(BEST_MODELS_PATH, index=False)

    summary_lines = ["Ringkasan Model Prediksi FAANG"]
    for row in best_models_frame.itertuples(index=False):
        row_metrics = metrics_frame[
            (metrics_frame["Stock"] == row.Stock) & (metrics_frame["Model"] == row.Best_Model)
        ].iloc[0]
        summary_lines.append(
            (
                f"- {row.Stock}: model terbaik {row.Best_Model} "
                f"(RMSE={row_metrics['RMSE']:.4f}, R2={row_metrics['R2']:.4f})"
            )
        )
    ML_SUMMARY_PATH.write_text("\n".join(summary_lines), encoding="utf-8")

    print("Machine learning selesai.")
    print(f"Metrics: {Path(METRICS_PATH)}")
    print(f"Best models: {Path(BEST_MODELS_PATH)}")
    print(f"Summary: {Path(ML_SUMMARY_PATH)}")
    print(f"Saved models: {Path(MODELS_DIR)}")
    print(f"Prediction charts: {Path(IMAGES_DIR)}")


if __name__ == "__main__":
    main()
