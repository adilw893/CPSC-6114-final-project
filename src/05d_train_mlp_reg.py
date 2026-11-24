
# Import packages
import os
import numpy as np
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV

# Declare files/folders
processed_dir = "data/processed/"
model_dir = "models/"
model_file = os.path.join(model_dir, "mlp_model_reg.pkl")

def main():

    # Load training data
    X_train = np.load(os.path.join(processed_dir, "X_train_reg.npy"))
    y_train = np.load(os.path.join(processed_dir, "y_train_reg.npy"))
    
    # Initialize MLP model
    mlp = MLPRegressor(max_iter=500, random_state=123, early_stopping=True)

    # Hyperparameter grid
    param_grid = {
        'hidden_layer_sizes': [(100,), (100, 50), (256, 128), (512, 256)],
        'alpha': [0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5],
        'learning_rate_init': [0.001, 0.003, 0.01, 0.03]
    }

    # Cross-validation
    grid_search = GridSearchCV(
        estimator=mlp,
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
