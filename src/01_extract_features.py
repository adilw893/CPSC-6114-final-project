
# Import packages
import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

# Declare files/folders
# TODO: update for real data instead of ESC placeholders
meta_file = "data/sample/ESC-50-master/meta/esc50.csv"
audio_dir = "data/sample/ESC-50-master/audio/"
output_dir = "data/processed/"
output_file = os.path.join(output_dir, "features.csv")

# Aggregation function
def aggregate_feature(feature_array, feature_name):
    return {
        f"{feature_name}_mean": np.mean(feature_array),
        f"{feature_name}_std": np.std(feature_array),
        f"{feature_name}_p95": np.percentile(feature_array, 95),
        f"{feature_name}_p05": np.percentile(feature_array, 5)
    }

# Feature extraction function
def extract_features(file_path):

    # Load file
    y, sr = librosa.load(file_path, sr=22050, duration=5.0)

    # Extract features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    
    features = {}

    # Perform aggregations
    for i in range(13):
        features.update(aggregate_feature(mfcc[i], f'mfcc_{i+1}'))

    features.update(aggregate_feature(spec_centroid, 'spec_centroid'))
    features.update(aggregate_feature(spec_bandwidth, 'spec_bandwidth'))
    features.update(aggregate_feature(spec_rolloff, 'spec_rolloff'))
    features.update(aggregate_feature(zcr, 'zcr'))
    features.update(aggregate_feature(rms, 'rms'))
    
    return features

def main():

    # Load metadata file
    meta_df = pd.read_csv(meta_file)
    
    all_features = []

    # Loop through all files
    # (tqdm progress bar included to make sure script doesn't hang)
    for index, row in tqdm(meta_df.iterrows(), total=len(meta_df)):
        file_name = row['filename']
        file_path = os.path.join(audio_dir, file_name)

        # Perform feature extraction
        file_features = extract_features(file_path)

        # Add target variable from metadata
        file_features['target'] = row['target']

        # Append to list
        all_features.append(file_features)

    # Export to csv
    features_df = pd.DataFrame(all_features)
    features_df.to_csv(output_file, index=False)

    print(f"Extracted features saved: {output_file}")

if __name__ == "__main__":
    main()
