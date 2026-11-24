
# Import packages
import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

# Declare files/folders
processed_dir = "data/processed/"
model_dir = "models/"
model_file = os.path.join(model_dir, "rf_model_reg.pkl")

def main():

    # Load training data
    X_train = np.load(os.path.join(processed_dir, "X_train_reg.npy"))
    y_train = np.load(os.path.join(processed_dir, "y_train_reg.npy"))
    
    # Initialize Random Forest model
    rf = RandomForestRegressor(random_state=123)

    # Hyperparameter grid
    param_grid = {
        'n_estimators': [50, 100, 300, 500],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10]
    }
    
    # Cross-validation
    grid_search = GridSearchCV(
        estimator=rf,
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
