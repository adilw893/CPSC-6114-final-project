
# TODO:
#   look into feature importance



# Import packages
import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import time
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Declare files/folders
processed_dir = "data/processed/"
model_dir = "models/"
plot_dir = "plots/"

def main():

    # Load data (training and test)
    X_train = np.load(os.path.join(processed_dir, "X_train_reg.npy"))
    X_test = np.load(os.path.join(processed_dir, "X_test_reg.npy"))
    y_train = np.load(os.path.join(processed_dir, "y_train_reg.npy"))
    y_test = np.load(os.path.join(processed_dir, "y_test_reg.npy"))

    # Trained models
    model_files = {
        "Random Forest": "rf_model_reg.pkl",
        "XGBoost": "xgb_model_reg.pkl",
        "SVM": "svm_model_reg.pkl",
        "MLP": "mlp_model_reg.pkl"
    }

    results = []

    # Loop through models
    for name, filename in model_files.items():

        # Load model
        filepath = os.path.join(model_dir, filename)
        model = joblib.load(filepath)

        # Generate predictions (and measure inference time)
        y_pred_train = model.predict(X_train)
        start = time.perf_counter()
        y_pred_test = model.predict(X_test)
        stop = time.perf_counter()
        pred_time = stop - start

        # Evaluation metrics
        rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
        rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
        mae_train = mean_absolute_error(y_train, y_pred_train)
        mae_test = mean_absolute_error(y_test, y_pred_test)
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)

        # Store results
        results.append({
            "Model": name,
            "Train RMSE": f"{rmse_train:.4f}",
            "Test RMSE": f"{rmse_test:.4f}",
            "Train MAE": f"{mae_train:.4f}",
            "Test MAE": f"{mae_test:.4f}",
            "Train R2": f"{r2_train:.4f}",
            "Test R2": f"{r2_test:.4f}",
            "Prediction Speed": f"{pred_time:.4f}"
        })

        # Produce actual vs. predicted plot
        plt.scatter(x=y_test, y=y_pred_test)
        low = min(np.min(y_test), np.min(y_pred_test))
        high = max(np.max(y_test), np.max(y_pred_test))
        plt.plot([low, high], [low, high], color='red', linestyle='--')
        plt.xlabel("Actual")
        plt.ylabel("Predicted")

        # Save image
        plot_path = os.path.join(plot_dir, f"act_vs_pred_{name.replace(' ', '_').lower()}.png")
        plt.savefig(plot_path)
        plt.close()

        # Produce residual vs. predicted plot
        residuals = y_test - y_pred_test
        plt.scatter(x=y_pred_test, y=residuals)
        plt.axhline(y=0, color='red', linestyle='--')
        plt.ylim(
            [min(np.min(residuals), -np.max(residuals)) - 0.01,
             max(np.max(residuals), -np.min(residuals)) + 0.01]
        )
        plt.xlabel("Predicted")
        plt.ylabel("Residuals")

        # Save image
        plot_path = os.path.join(plot_dir, f"resid_vs_pred_{name.replace(' ', '_').lower()}.png")
        plt.savefig(plot_path)
        plt.close()

    # Add dummy model for baseline
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(X_train, y_train)

    # Dummy - generate predictions (and measure inference time)
    y_pred_train = dummy.predict(X_train)
    start = time.perf_counter()
    y_pred_test = dummy.predict(X_test)
    stop = time.perf_counter()
    pred_time = stop - start

    # Dummy - evaluation metrics
    rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
    mae_train = mean_absolute_error(y_train, y_pred_train)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)

    # Dummy - store results
    results.append({
        "Model": "Baseline (mean)",
        "Train RMSE": f"{rmse_train:.4f}",
        "Test RMSE": f"{rmse_test:.4f}",
        "Train MAE": f"{mae_train:.4f}",
        "Test MAE": f"{mae_test:.4f}",
        "Train R2": f"{r2_train:.4f}",
        "Test R2": f"{r2_test:.4f}",
        "Prediction Speed": f"{pred_time:.4f}"
    })

    # Print out results
    results_df = pd.DataFrame(results)
    print(results_df.sort_values(by="Test RMSE"))

if __name__ == "__main__":
    main()
