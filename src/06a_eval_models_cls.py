
# TODO:
#   look into feature importance
#   consider micro-averages too (in addition to macro, if imbalanced classes)



# Import packages
import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import time
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, precision_score, recall_score, f1_score

# Declare files/folders
processed_dir = "data/processed/"
model_dir = "models/"
plot_dir = "plots/"

def main():

    # Load test data
    X_train = np.load(os.path.join(processed_dir, "X_train_cls.npy"))
    X_test = np.load(os.path.join(processed_dir, "X_test_cls.npy"))
    y_train = np.load(os.path.join(processed_dir, "y_train_cls.npy"))
    y_test = np.load(os.path.join(processed_dir, "y_test_cls.npy"))

    # Trained models
    model_files = {
        "Random Forest": "rf_model_cls.pkl",
        "XGBoost": "xgb_model_cls.pkl",
        "SVM": "svm_model_cls.pkl",
        "MLP": "mlp_model_cls.pkl"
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
        accuracy_train = accuracy_score(y_train, y_pred_train)
        accuracy_test = accuracy_score(y_test, y_pred_test)
        precision_train = precision_score(y_train, y_pred_train, average='macro', zero_division=0)
        precision_test = precision_score(y_test, y_pred_test, average='macro', zero_division=0)
        recall_train = recall_score(y_train, y_pred_train, average='macro', zero_division=0)
        recall_test = recall_score(y_test, y_pred_test, average='macro', zero_division=0)
        f1_train = f1_score(y_train, y_pred_train, average='macro', zero_division=0)
        f1_test = f1_score(y_test, y_pred_test, average='macro', zero_division=0)

        # Store results
        results.append({
            "Model": name,
            "Train Accuracy": f"{accuracy_train:.4f}",
            "Test Accuracy": f"{accuracy_test:.4f}",
            "Train Precision": f"{precision_train:.4f}",
            "Test Precision": f"{precision_test:.4f}",
            "Train Recall": f"{recall_train:.4f}",
            "Test Recall": f"{recall_test:.4f}",
            "Train F1-Score": f"{f1_train:.4f}",
            "Test F1-Score": f"{f1_test:.4f}",
            "Prediction Speed": f"{pred_time:.4f}"
        })

        # Produce confusion matrix
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred_test,
            labels=[0, 1, 2],
            colorbar=False
        )

        # Save image
        plot_path = os.path.join(plot_dir, f"confusion_matrix_{name.replace(' ', '_').lower()}.png")
        plt.savefig(plot_path)

    # Add dummy model for baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)

    # Dummy - generate predictions (and measure inference time)
    y_pred_train = dummy.predict(X_train)
    start = time.perf_counter()
    y_pred_test = dummy.predict(X_test)
    stop = time.perf_counter()
    pred_time = stop - start

    # Dummy - evaluation metrics
    accuracy_train = accuracy_score(y_train, y_pred_train)
    accuracy_test = accuracy_score(y_test, y_pred_test)
    precision_train = precision_score(y_train, y_pred_train, average='macro', zero_division=0)
    precision_test = precision_score(y_test, y_pred_test, average='macro', zero_division=0)
    recall_train = recall_score(y_train, y_pred_train, average='macro', zero_division=0)
    recall_test = recall_score(y_test, y_pred_test, average='macro', zero_division=0)
    f1_train = f1_score(y_train, y_pred_train, average='macro', zero_division=0)
    f1_test = f1_score(y_test, y_pred_test, average='macro', zero_division=0)

    # Dummy - store results
    results.append({
        "Model": "Baseline (most frequent)",
        "Train Accuracy": f"{accuracy_train:.4f}",
        "Test Accuracy": f"{accuracy_test:.4f}",
        "Train Precision": f"{precision_train:.4f}",
        "Test Precision": f"{precision_test:.4f}",
        "Train Recall": f"{recall_train:.4f}",
        "Test Recall": f"{recall_test:.4f}",
        "Train F1-Score": f"{f1_train:.4f}",
        "Test F1-Score": f"{f1_test:.4f}",
        "Prediction Speed": f"{pred_time:.4f}"
    })

    # Print out results
    results_df = pd.DataFrame(results)
    print(results_df.sort_values(by="Test Accuracy", ascending=False))

if __name__ == "__main__":
    main()
