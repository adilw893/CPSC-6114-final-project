
# Import packages
import os
import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV

# Declare files/folders
processed_dir = "data/processed/"
model_dir = "models/"
model_file = os.path.join(model_dir, "xgb_model_reg.pkl")

def main():

    # Load training data
    X_train = np.load(os.path.join(processed_dir, "X_train_reg.npy"))
    y_train = np.load(os.path.join(processed_dir, "y_train_reg.npy"))

    # Initialize XGBoost model
    xgb = XGBRegressor(tree_method='hist', random_state=123)

    # Hyperparameter grid
    param_grid = {
        'n_estimators': [100, 300, 500, 700],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.001, 0.005, 0.01, 0.1, 0.2]
    }

    # Cross-validation
    grid_search = GridSearchCV(
        estimator=xgb,
        param_grid=param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=2 # Prints progress
    )
    
    grid_search.fit(X_train, y_train)
    
    # Print details
    print(f"Best Parameters: {grid_search.best_params_}")
    
    # Export best model
    best_model = grid_search.best_estimator_
    joblib.dump(best_model, model_file)
    print(f"Saved to: {model_file}")

if __name__ == "__main__":
    main()
