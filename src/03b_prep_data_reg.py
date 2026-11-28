
# Import packages
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Declare files/folders
input_data = "data/processed/features.csv"
processed_dir = "data/processed/"
scaler_dir = "models/"
scaler_file = os.path.join(scaler_dir, "scaler_reg.pkl")

def main():
        
    # Load input data
    df = pd.read_csv(input_data)
    
    # Create X and y
    # (drop other RMS features to avoid leakage)
    X = df.drop(columns=['target', 'rms_mean', 'rms_std', 'rms_p95', 'rms_p05'])
    y = df['rms_mean']
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=111
    )
    
    # Scale features (due to different magnitudes)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Export train/test data
    np.save(os.path.join(processed_dir, "X_train_reg.npy"), X_train_scaled)
    np.save(os.path.join(processed_dir, "X_test_reg.npy"), X_test_scaled)
    np.save(os.path.join(processed_dir, "y_train_reg.npy"), y_train)
    np.save(os.path.join(processed_dir, "y_test_reg.npy"), y_test)

    print(f"Train test splits saved: {processed_dir}")

    # Export scaler
    joblib.dump(scaler, scaler_file)
    print(f"Fitted scaler saved: {scaler_file}")

if __name__ == "__main__":
    main()
