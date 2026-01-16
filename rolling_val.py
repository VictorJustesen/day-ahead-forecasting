import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")


class RollingValidator:

    def __init__(self, n_splits=7, min_train_months=36):
        self.n_splits = n_splits
        self.min_train_months = min_train_months

    def validate(
        self, X, y, model_class, model_params, metric_funcs=None, verbose=True
    ):
        if metric_funcs is None:
            metric_funcs = {"MAE": mean_absolute_error}

        all_predictions = []
        fold_metrics = []
        traind_models = []

        total_hours = len(X)
        min_train_hours = self.min_train_months * 30 * 24

        remaining_hours = total_hours - min_train_hours
        test_size = remaining_hours // self.n_splits

        for fold in range(1, self.n_splits + 1):
            train_end_idx = min_train_hours + (fold - 1) * test_size
            test_start_idx = train_end_idx
            test_end_idx = min(train_end_idx + test_size, total_hours)

            X_train = X.iloc[:train_end_idx]
            X_test = X.iloc[test_start_idx:test_end_idx]
            y_train = y.iloc[:train_end_idx]
            y_test = y.iloc[test_start_idx:test_end_idx]

            if len(X_test) == 0:
                break

            if verbose:
                print(f"Fold {fold}/{self.n_splits}")
                print(f"  Train: {len(X_train)} samples")
                print(f"  Test: {len(X_test)} samples")

            model = model_class(**model_params)
            model.fit(X_train, y_train)
            traind_models.append(model)

            y_pred = model.predict(X_test)

            metrics = {"fold": fold}
            for metric_name, metric_func in metric_funcs.items():
                metrics[metric_name] = metric_func(y_test, y_pred)
                if verbose:
                    print(f"  {metric_name}: {metrics[metric_name]:.2f}")

            metrics["test_start"] = X_test.index.min()
            metrics["test_end"] = X_test.index.max()
            fold_metrics.append(metrics)

            pred_df = pd.DataFrame(
                {"actual": y_test, "predicted": y_pred, "fold": fold},
                index=y_test.index,
            )
            all_predictions.append(pred_df)

        predictions_df = pd.concat(all_predictions)
        metrics_df = pd.DataFrame(fold_metrics)

        if verbose:
            print("Aggregate:")
            for metric_name in metric_funcs.keys():
                mean_val = metrics_df[metric_name].mean()
                std_val = metrics_df[metric_name].std()
                print(f"{metric_name}: {mean_val:.2f} +/- {std_val:.2f}")

        return predictions_df, metrics_df, traind_models

    def plot_validation_results(
        self, metrics_df, predictions_df, target_name="Target", figsize=(16, 12)
    ):
        fig, axes = plt.subplots(3, 2, figsize=figsize)
        fig.subplots_adjust(hspace=0.3, wspace=0.3)

        ax1 = plt.subplot(3, 1, 1)
        fold_nums = metrics_df["fold"].values
        mae_vals = metrics_df["MAE"].values

        ax1.plot(fold_nums, mae_vals, marker="o", color="green")
        ax1.axhline(mae_vals.mean(), color="red", linestyle="--")
        ax1.set_xlabel("Fold")
        ax1.set_ylabel("MAE")
        ax1.set_title(f"{target_name}: Performance")
        ax1.grid(True, alpha=0.3)

        ax2 = plt.subplot(3, 1, 2)
        sample_df = predictions_df.iloc[:: max(1, len(predictions_df) // 2000)]
        ax2.plot(sample_df.index, sample_df["actual"], label="Actual", color="black")
        ax2.plot(
            sample_df.index, sample_df["predicted"], label="Predicted", color="blue"
        )
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Value")
        ax2.set_title(f"{target_name}: Predictions")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        ax3 = plt.subplot(3, 2, 5)
        residuals = predictions_df["actual"] - predictions_df["predicted"]
        residuals_clean = residuals[np.isfinite(residuals)]
        if len(residuals_clean) > 0:
            ax3.hist(residuals_clean, bins=50, color="steelblue")
            ax3.axvline(0, color="red", linestyle="--")
        ax3.set_xlabel("Residual")
        ax3.set_ylabel("Frequency")
        ax3.set_title("Residuals")
        ax3.grid(True, alpha=0.3, axis="y")

        ax4 = plt.subplot(3, 2, 6)
        mae_mean = metrics_df["MAE"].mean()
        improvements = ((mae_mean - metrics_df["MAE"]) / mae_mean) * 100
        colors = ["green" if x > 0 else "red" for x in improvements]
        ax4.bar(metrics_df["fold"], improvements, color=colors)
        ax4.axhline(0, color="black")
        ax4.set_xlabel("Fold")
        ax4.set_ylabel("% vs mean")
        ax4.set_title("Fold performance")
        ax4.grid(True, alpha=0.3, axis="y")

        plt.suptitle(f"{target_name}")
        return fig


def optimize_trading_treshold(
    predictions_df,
    spot_prices,
    imbalance_prices,
    benchmark_prices,
    transaction_cost=0.185,
    tresholds=None,
):
    if tresholds is None:
        tresholds = [0, 5, 10, 15, 20, 25, 30, 40, 50]

    results = []
    for thresh in tresholds:
        signal = np.zeros(len(predictions_df))

        buy_mask = predictions_df["predicted"].values > spot_prices.values + thresh
        signal[buy_mask] = 1

        short_mask = predictions_df["predicted"].values < spot_prices.values - thresh
        signal[short_mask] = -1

        gross_pnl = signal * (imbalance_prices.values - spot_prices.values)
        costs = np.abs(signal) * transaction_cost
        net_pnl = gross_pnl - costs

        num_trades = np.sum(np.abs(signal))
        total_pnl = np.sum(net_pnl)
        avg_pnl = total_pnl / num_trades if num_trades > 0 else 0

        results.append(
            {
                "threshold": thresh,
                "num_trades": num_trades,
                "total_pnl": total_pnl,
                "avg_pnl_per_trade": avg_pnl,
                "gross_pnl": np.sum(gross_pnl),
                "total_costs": np.sum(costs),
            }
        )

    results_df = pd.DataFrame(results)
    best_idx = results_df["total_pnl"].idxmax()
    best_treshold = results_df.loc[best_idx, "threshold"]

    return best_treshold, results_df
