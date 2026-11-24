
# Import packages
import os
import librosa
import numpy as np
import pandas as pd
import subprocess
import tempfile
from tqdm import tqdm

# Declare files/folders
meta_file = "data/raw/metadata.csv" # TODO: populate this file with class labels
audio_dir = "data/raw/"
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
def extract_features(file_path, start_time, stop_time):

    # Make temporary file path for .mov to .wav conversion
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)

    # Run ffmpeg conversion as a terminal subprocess
    try:
        subprocess.run(
            [
                "ffmpeg", # need to have ffmpeg installed
                "-y", # allow overwrite of temp file
                "-i", file_path, # input
                "-ss", str(start_time), # start time (from metadata)
                "-t", str(stop_time - start_time), # length (from metadata)
                "-ac", "1", # mono
                "-ar", "22050", # sampling rate
                "-vn", # drop video track
                wav_path, # output
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        # Load file
        y, sr = librosa.load(wav_path, sr=22050)

    # Clean up temp file
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)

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
        start_time = row['starttime']
        stop_time = row['stoptime']

        # Perform feature extraction
        file_features = extract_features(file_path, start_time, stop_time)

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
