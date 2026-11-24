
# Import packages
import os
import numpy as np
import joblib
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV

# Declare files/folders
processed_dir = "data/processed/"
model_dir = "models/"
model_file = os.path.join(model_dir, "svm_model_reg.pkl")

def main():

    # Load training data
    X_train = np.load(os.path.join(processed_dir, "X_train_reg.npy"))
    y_train = np.load(os.path.join(processed_dir, "y_train_reg.npy"))
    
    # Initialize SVR model
    svm = SVR(kernel='rbf') # no random state for SVR
    
    # Hyperparameter grid
    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],
        'gamma': [0.0001, 0.001, 0.01, 0.1, 1],
        'epsilon': [0.00001, 0.0001, 0.001, 0.01, 0.1] # regression-only parameter
    }

    # Cross-validation
    grid_search = GridSearchCV(
        estimator=svm,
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
