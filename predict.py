import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import Ridge
import matplotlib.pyplot as plt
from rolling_val import RollingValidator, optimize_trading_treshold
import warnings

warnings.filterwarnings("ignore")

input_file = "feature_engineered_data.csv"
targets = ["ImbalancePrice_EUR_DK1", "ImbalancePrice_EUR_DK2"]
models_to_run = ["xgboost", "arx"]

initial_trin_months = 36
retrain_frequency_months = 3
expanding_window = True
transaction_cost = 0.185

xgb_params = {
    "n_estimators": 1000,
    "learning_rate": 0.1,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}


def load_data():
    print(f"Loading {input_file}")
    df = pd.read_csv(input_file, parse_dates=["HourUTC"], index_col="HourUTC")
    df.sort_index(inplace=True)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def visualize_market_prices(df_trade, title):
    subset = df_trade.iloc[-168:]

    fig, ax = plt.subplots(figsize=(16, 6))

    ax.plot(subset.index, subset["Spot_Price"], label="Spot price", color="black")
    ax.plot(
        subset.index,
        subset["TSO_Imbalance_Price"],
        label="Imbalance price",
        color="red",
    )
    ax.plot(
        subset.index,
        subset["Predicted_Price"],
        label="Prediction",
        color="green",
        linestyle="--",
    )
    ax.fill_between(
        subset.index,
        subset["Spot_Price"],
        subset["TSO_Imbalance_Price"],
        color="gray",
        alpha=0.15,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("EUR/MWh")
    ax.set_title(f"{title} - last week")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def compare_all_models(df, target, all_model_results):
    xgb_preds = all_model_results["xgboost"]["predictions"]
    arx_preds = all_model_results["arx"]["predictions"]

    benchmark_col = f"{target}_lag24"

    common_idx = xgb_preds.index.intersection(arx_preds.index)
    subset = common_idx[-168:]

    actual = xgb_preds.loc[subset, "actual"]
    xgb_pred = xgb_preds.loc[subset, "predicted"]
    arx_pred = arx_preds.loc[subset, "predicted"]
    benchmark = df.loc[subset, benchmark_col]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

    ax1.plot(subset, actual, label="Actual", color="black")
    ax1.plot(subset, xgb_pred, label="XGBoost", color="blue", linestyle="--")
    ax1.plot(subset, arx_pred, label="ARX", color="orange", linestyle="--")
    ax1.plot(subset, benchmark, label="Lag 24h", color="gray", linestyle=":")
    ax1.set_ylabel("Price (EUR/MWh)")
    ax1.set_title(f"{target} - model comparision")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    xgb_error = np.abs(actual - xgb_pred)
    arx_error = np.abs(actual - arx_pred)
    benchmark_error = np.abs(actual - benchmark)

    ax2.plot(
        subset, xgb_error, label=f"XGBoost (MAE: {xgb_error.mean():.2f})", color="blue"
    )
    ax2.plot(
        subset, arx_error, label=f"ARX (MAE: {arx_error.mean():.2f})", color="orange"
    )
    ax2.plot(
        subset,
        benchmark_error,
        label=f"Lag 24h (MAE: {benchmark_error.mean():.2f})",
        color="gray",
    )
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Absolute error (EUR/MWh)")
    ax2.set_title("Prediction errors")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("Model performance (last week):")
    print(f"XGBoost: MAE {xgb_error.mean():.2f}")
    print(f"ARX: MAE {arx_error.mean():.2f}")
    print(f"Lag 24h: MAE {benchmark_error.mean():.2f}")


def run_trading_simulation(df_trade, title, best_threshold, transaction_cost):
    predicted_price = df_trade["Predicted_Price"]

    signal = np.zeros(len(df_trade))

    buy_mask = df_trade["Spot_Price"] < predicted_price - best_threshold
    signal[buy_mask] = 1

    short_mask = df_trade["Spot_Price"] > predicted_price + best_threshold
    signal[short_mask] = -1

    gross_pnl = signal * (df_trade["TSO_Imbalance_Price"] - df_trade["Spot_Price"])
    costs = np.abs(signal) * transaction_cost
    net_pnl = gross_pnl - costs

    num_trades = np.sum(np.abs(signal))
    total_pnl = np.sum(net_pnl)
    avg_pnl = total_pnl / num_trades if num_trades > 0 else 0

    print(f"Trading: {title}")
    print(f"Threshold: €{best_threshold}")
    print(f"Trades: {num_trades:.0f}")
    print(f"Total PnL: €{total_pnl:,.0f}")
    print(f"Avg per trade: €{avg_pnl:.2f}")

    df_trade["cum_pnl"] = net_pnl.cumsum()

    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(df_trade.index, df_trade["cum_pnl"], color="green")
    ax.axhline(0, color="black")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative PnL (EUR)")
    ax.set_title(f"Trading PnL: {title}")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def run_model(df):
    for target in targets:
        print(f"Target: {target}")

        current_prices = [c for c in df.columns if "Price_EUR" in c and "lag" not in c]
        imbalance_cols = [c for c in df.columns if "Imbalance" in c and "lag" not in c]
        cols_to_exclude = current_prices + imbalance_cols + [target]
        feature_cols = [c for c in df.columns if c not in cols_to_exclude]

        X = df[feature_cols].copy()
        y = df[target].copy()

        valid_mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[valid_mask]
        y = y[valid_mask]

        print(f"Samples: {len(X):,} Features: {len(feature_cols)}")
        print(f"Date range: {X.index.min()} to {X.index.max()}")

        all_model_results = {}

        for model_name in models_to_run:
            print(f"MODEL: {model_name.upper()}")

            if model_name == "xgboost":
                model_class = xgb.XGBRegressor
                model_params = xgb_params.copy()
            elif model_name == "arx":
                model_class = Ridge
                model_params = {"alpha": 0.1}
            else:
                continue

            validator = RollingValidator(n_splits=7)

            predictions_df, metrics_df, traind_models = validator.validate(
                X=X,
                y=y,
                model_class=model_class,
                model_params=model_params,
                metric_funcs={"MAE": mean_absolute_error},
                verbose=True,
            )

            all_model_results[model_name] = {
                "predictions": predictions_df,
                "metrics": metrics_df,
                "models": traind_models,
            }

        print(f"model comparison: {target}")

        comparison_data = []
        for model_name, results in all_model_results.items():
            metrics = results["metrics"]
            comparison_data.append(
                {
                    "Model": model_name.upper(),
                    "Mean MAE": metrics["MAE"].mean(),
                }
            )

        benchmark_col = f"{target}_lag24"
        if benchmark_col in df.columns:
            benchmark_preds = all_model_results["xgboost"]["predictions"]
            benchmark_actual = benchmark_preds["actual"]
            benchmark_lag = df.loc[benchmark_preds.index, benchmark_col]
            lag_mae = mean_absolute_error(benchmark_actual, benchmark_lag)

            comparison_data.append(
                {
                    "Model": "LAG 24H",
                    "Mean MAE": lag_mae,
                }
            )

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values("Mean MAE")
        print(comparison_df.to_string(index=False))

        compare_all_models(df, target, all_model_results)

        best_model_name = comparison_df.iloc[0]["Model"].lower()
        print(f"Trading with best model: {best_model_name.upper()}")

        best_results = all_model_results[best_model_name]
        all_test_preds = best_results["predictions"]

        spot_col = f'Price_EUR_{target.split("_")[-1]}'
        benchmark_col = f"{target}_lag24"

        if spot_col in df.columns and benchmark_col in df.columns:
            pred_indices = all_test_preds.index

            best_treshold, treshold_results = optimize_trading_treshold(
                predictions_df=all_test_preds,
                spot_prices=df.loc[pred_indices, spot_col],
                imbalance_prices=all_test_preds["actual"],
                benchmark_prices=df.loc[pred_indices, benchmark_col],
                transaction_cost=transaction_cost,
                tresholds=[0, 1, 5, 10, 15, 20, 25, 30, 40, 50],
            )

            print(f"Best threshold: €{best_treshold}")
            print(
                f"Total PnL: €{treshold_results.loc[treshold_results['threshold']==best_treshold, 'total_pnl'].values[0]:,.0f}"
            )

            df_trade = pd.DataFrame(
                {
                    "Spot_Price": df.loc[all_test_preds.index, spot_col],
                    "Predicted_Price": all_test_preds["predicted"],
                    "TSO_Imbalance_Price": all_test_preds["actual"],
                    "Benchmark_Pred": df.loc[all_test_preds.index, benchmark_col],
                }
            )

            visualize_market_prices(df_trade, f"{target} ({best_model_name.upper()})")
            run_trading_simulation(
                df_trade,
                f"{target} ({best_model_name.upper()})",
                best_treshold,
                transaction_cost,
            )


if __name__ == "__main__":
    df = load_data()
    run_model(df)