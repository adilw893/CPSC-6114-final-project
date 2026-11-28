# TODO:

#   Andrew - perform feature extraction (copy in same logic as data preprocessing scripts)
#   Andrew - load in ultimately selected model (can use placeholder for now just to get functionality down)
#   Andrew - use model to make prediction on new data

#   TBD - produce some sort of data viz - TBD, Andrew to think about more what we want to display



# Import packages
import base64
import io
import joblib
import librosa
import numpy as np
import os
import pandas as pd
import streamlit as st
import subprocess
import tempfile
from gtts import gTTS
from pathlib import Path

# Declare files/folders
model_dir = "models/"
scaler_file = os.path.join(model_dir, "scaler_cls.pkl")
model_file = os.path.join(model_dir, "mlp_model_cls.pkl")

##########################################################
# PERFORM THE EXACT SAME FEATURE EXTRACTION AS 01 SCRIPT #
##########################################################

# Aggregation function
def aggregate_feature(feature_array, feature_name):
    return {
        f"{feature_name}_mean": np.mean(feature_array),
        f"{feature_name}_std": np.std(feature_array),
        f"{feature_name}_p95": np.percentile(feature_array, 95),
        f"{feature_name}_p05": np.percentile(feature_array, 5)
    }

# Feature extraction function
def extract_features(uploaded_audio):

    # Make temporary file path for uploaded audio
    suffix = Path(getattr(uploaded_audio, "name", "audio.wav")).suffix or ".wav"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    wav_path = None

    # Load file (additionally converting .mov to wav if needed)
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(uploaded_audio.getvalue())

        load_path = tmp_path

        # Run ffmpeg conversion as a terminal subprocess (for video files)
        if suffix.lower() == ".mov":
            fd_wav, wav_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd_wav)
            subprocess.run(
                [
                    "ffmpeg", # need to have ffmpeg installed
                    "-y", # allow overwrite of temp file
                    "-i", tmp_path, # input
                    "-ac", "1", # mono
                    "-ar", "22050", # sampling rate
                    "-vn", # drop video track
                    wav_path, # output
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            load_path = wav_path

        # Load file
        y, sr = librosa.load(load_path, sr=22050)

    # Clean up temp files
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if wav_path and os.path.exists(wav_path):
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

# Load model and scaler files (cache for speed)
@st.cache_resource
def load_classifier():

    model = joblib.load(model_file)
    scaler = joblib.load(scaler_file)

    return model, scaler

# Prediction labels
class_labels = {
    0: "No fizz",
    1: "Low fizz",
    2: "High fizz"
}

# Generate prediction
def predict_class(uploaded_audio, model, scaler):

    # Extract features, convert to DF, scale
    features = extract_features(uploaded_audio)
    features_df = pd.DataFrame([features])
    scaled_features = scaler.transform(features_df)

    # Make prediction and return text label
    prediction = model.predict(scaled_features)[0]
    prediction_text = class_labels.get(int(prediction))
    return prediction_text

# --- Page Configuration ---
st.set_page_config(
    page_title="ChemSound AI | Accessible Lab Diagnostics",
    page_icon="🧪",
    layout="wide"
)

# --- Helper: Load Background Wallpaper ---
def get_background_css() -> str:
    app_dir = Path(__file__).parent
    root_dir = app_dir.parent

    candidates = [
        app_dir / "background_light.jpg",
        app_dir / "background_light.png",
        app_dir / "background_light.jpeg",
        app_dir / "background.jpg",
        app_dir / "background.png",
        root_dir / "background_light.jpg",
    ]
    img_file = next((p for p in candidates if p.exists()), None)

    if img_file is None:
        st.warning("Background image not found. Make sure background_light.jpg is inside the app/ folder.")
        return "background-color: #FFFFFF !important;"

    mime = "image/png" if img_file.suffix.lower() == ".png" else "image/jpeg"
    encoded = base64.b64encode(img_file.read_bytes()).decode()

    return f"""
        background-image: url("data:{mime};base64,{encoded}") !important;
        background-size: cover !important;
        background-position: center !important;
        background-repeat: no-repeat !important;
        background-attachment: fixed !important;
    """

bg_css = get_background_css()

# --- Clinical Theme + Light Chemistry Wallpaper ---
st.markdown(
    f"""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">

    <style>
    /* Apply your custom chemistry wallpaper to the main app container */
    [data-testid="stAppViewContainer"], .stApp {{
        {bg_css}
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #1A202C !important;
    }}

    /* Keep inner main container transparent so background shows through */
    [data-testid="stMain"] {{
        background: transparent !important;
    }}

    /* Hide Streamlit's default developer toolbar & Deploy button */
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stHeader"],
    .stDeployButton {{
        display: none !important;
        visibility: hidden !important;
    }}

    /* Remove excess top padding so banner sits flush at top */
    .block-container {{
        padding-top: 0rem !important;
        padding-bottom: 3rem !important;
        max-width: 1180px !important;
    }}

    /* Top Accessibility Notice Bar */
    .top-alert-bar {{
        background-color: #1B5E20;
        color: #FFFFFF !important;
        padding: 0.65rem 1.5rem;
        font-size: 0.9rem;
        font-weight: 600;
        text-align: center;
        border-radius: 0 0 10px 10px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    }}

    /* Frosted White Header Bar */
    .nav-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        background-color: rgba(255, 255, 255, 0.88);
        backdrop-filter: blur(6px);
        padding: 0.85rem 1.4rem;
        border: 1px solid rgba(203, 213, 224, 0.9);
        border-radius: 12px;
        margin-bottom: 1.25rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
    }}
    .brand-logo {{
        font-size: 1.85rem;
        font-weight: 800;
        color: #2E7D32 !important;
        letter-spacing: -0.02em;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }}
    .brand-tagline {{
        font-size: 0.9rem;
        font-weight: 700;
        color: #1B5E20 !important;
        background-color: #E6F4EA;
        border: 1px solid #C6E6D0;
        padding: 0.3rem 0.9rem;
        border-radius: 999px;
    }}

    /* Hero Section (Frosted Mint/White Panel letting wallpaper peek through) */
    .hero-banner {{
        background: linear-gradient(135deg, rgba(241, 248, 244, 0.9) 0%, rgba(255, 255, 255, 0.88) 100%);
        backdrop-filter: blur(6px);
        border: 1.5px solid #C6E6D0;
        border-radius: 16px;
        padding: 2rem 2.4rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.05);
    }}
    .hero-eyebrow {{
        text-transform: uppercase;
        font-size: 0.82rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        color: #2E7D32 !important;
        margin-bottom: 0.45rem;
    }}
    .hero-title {{
        font-size: 2.35rem;
        font-weight: 800;
        color: #000000 !important;
        line-height: 1.2;
        margin-bottom: 0.7rem;
    }}
    .hero-subtitle {{
        font-size: 1.08rem;
        font-weight: 500;
        color: #1A202C !important;
        line-height: 1.6;
        max-width: 800px;
        margin: 0;
    }}

    /* Primary Pill Action Buttons */
    div.stButton > button {{
        background-color: #2E7D32 !important;
        color: #FFFFFF !important;
        border: 2px solid #2E7D32 !important;
        border-radius: 999px !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 10px rgba(46, 125, 50, 0.2) !important;
    }}
    div.stButton > button p {{
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }}
    div.stButton > button:hover {{
        background-color: #1B5E20 !important;
        border-color: #1B5E20 !important;
        transform: translateY(-1px);
    }}

    /* Frosted Clinical Cards */
    .clinical-card {{
        background-color: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(6px);
        border: 1px solid #CBD5E0;
        border-radius: 14px;
        padding: 1.4rem 1.5rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        margin-bottom: 1rem;
    }}
    .clinical-card h4 {{
        color: #1B5E20 !important;
        font-weight: 700 !important;
        font-size: 1.15rem !important;
        margin-top: 0 !important;
        margin-bottom: 0.4rem !important;
    }}
    .clinical-card p {{
        color: #1A202C !important;
        font-size: 0.96rem !important;
        line-height: 1.5 !important;
        margin: 0 !important;
    }}

    /* Prediction Result Card (High-Contrast Diagnostic Output) */
    .diagnostic-result-card {{
        background-color: rgba(255, 255, 255, 0.95);
        border-left: 6px solid #2E7D32;
        border-top: 1px solid #CBD5E0;
        border-right: 1px solid #CBD5E0;
        border-bottom: 1px solid #CBD5E0;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.07);
    }}
    .diagnostic-result-label {{
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #2E7D32 !important;
        margin-bottom: 0.25rem;
    }}
    .diagnostic-result-value {{
        font-size: 1.6rem;
        font-weight: 800;
        color: #000000 !important;
        margin: 0;
    }}

    /* Clean borders on audio input & file uploader */
    [data-testid="stAudioInput"], [data-testid="stFileUploader"] section {{
        background-color: rgba(255, 255, 255, 0.92) !important;
        border: 1.5px solid #2E7D32 !important;
        border-radius: 12px !important;
        padding: 0.85rem !important;
    }}

    /* Options popover trigger */
    div[data-testid="stPopover"] button {{
        background-color: rgba(255, 255, 255, 0.9) !important;
        border: 1.5px solid #2E7D32 !important;
        border-radius: 999px !important;
        color: #1B5E20 !important;
        padding: 0.35rem 0.95rem !important;
    }}
    div[data-testid="stPopover"] button p {{
        color: #1B5E20 !important;
        font-weight: 700 !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- 1. Top Accessibility Notice Bar & Navigation Header ---
st.markdown(
    """
    <div class="top-alert-bar">
        Accessible Laboratory Audio Recognition &bull; Designed with Spoken Feedback for Visually Impaired Students
    </div>
    <div class="nav-header">
        <div class="brand-logo">🧪 ChemSound AI</div>
        <div class="brand-tagline">Accessible Lab Diagnostics</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Options Popover (Profile, Settings, Help) ---
with st.popover("⋮ Options & Accessibility Settings"):
    menu_section = st.radio(
        "Navigation",
        ["👤 Student Profile", "⚙️ Audio Settings", "❓ Lab Guide & Help"],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.divider()

    if menu_section == "👤 Student Profile":
        user_name = st.text_input("Student Name", value="Lab Student", key="profile_name")
        st.caption(f"Active Session: **{user_name}** &bull; Chemistry Lab (Accessible Mode)")

    elif menu_section == "⚙️ Audio Settings":
        st.session_state["slow_speech"] = st.toggle(
            "Slower spoken feedback",
            value=st.session_state.get("slow_speech", False),
            help="Slows down the text-to-speech voice for easier listening."
        )
        st.session_state["auto_speak"] = st.toggle(
            "Auto-play spoken result",
            value=st.session_state.get("auto_speak", True),
            help="Automatically reads the prediction aloud as soon as it is ready."
        )

    elif menu_section == "❓ Lab Guide & Help":
        st.markdown(
            "1. Select **Record Sound** to capture a live chemistry experiment using your microphone.\n"
            "2. Or select **Upload Audio File** to analyze a previously saved reaction recording.\n"
            "3. Listen for the automated spoken prediction result.\n\n"
            "*Note: Always follow laboratory safety protocols and instructor supervision.*"
        )

# --- 2. Hero Section ---
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-eyebrow">Acoustic Experiment Recognition</div>
        <div class="hero-title">An Accessible Chemistry Laboratory Assistant</div>
        <p class="hero-subtitle">
            Welcome to ChemSound AI. Capture live experiment audio or upload an existing
            recording below to receive immediate visual and spoken diagnostic feedback.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 3. Two Primary Pill Action Buttons ---
if "input_mode" not in st.session_state:
    st.session_state["input_mode"] = None

btn_col1, btn_col2 = st.columns(2)

with btn_col1:
    if st.button("🎙️ Record Sound", use_container_width=True):
        st.session_state["input_mode"] = "record"

with btn_col2:
    if st.button("📁 Upload Audio File", use_container_width=True):
        st.session_state["input_mode"] = "upload"

# --- 4. Active Audio Ingestion Tool ---
audio_data = None

if st.session_state["input_mode"] == "record":
    st.markdown("#### Live Experiment Microphone Capture")
    audio_data = st.audio_input("Click the microphone icon below to record your experiment sound:")

elif st.session_state["input_mode"] == "upload":
    st.markdown("#### Upload Experiment Audio Clip")
    audio_data = st.file_uploader(
        "Select an experiment audio file (.wav, .mp3, .ogg, .m4a, .mov):",
        type=["wav", "mp3", "ogg", "m4a", "mov"],
    )

# --- 5. Communicate Prediction (Printed & Spoken) ---
if audio_data is not None:
    st.markdown("**Captured Experiment Audio:**")
    if Path(audio_data.name).suffix.lower() == ".mov":
        st.video(audio_data)
    else:
        st.audio(audio_data)

    model, scaler = load_classifier()
    prediction_text = predict_class(audio_data, model, scaler)
    
    st.markdown(
        f"""
        <div class="diagnostic-result-card">
            <div class="diagnostic-result-label">Diagnostic Audio Result</div>
            <div class="diagnostic-result-value">{prediction_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Speak prediction aloud using Google Text-to-Speech (gTTS)
    tts = gTTS(
        text=prediction_text,
        lang="en",
        slow=st.session_state.get("slow_speech", False)
    )
    audio_buffer = io.BytesIO()
    tts.write_to_fp(audio_buffer)
    audio_buffer.seek(0)

    st.audio(
        audio_buffer,
        format="audio/mp3",
        autoplay=st.session_state.get("auto_speak", True)
    )

# --- 6. 3-Column Feature Cards ---
st.markdown("<br>", unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(
        """
        <div class="clinical-card">
            <h4>Live Lab Recording</h4>
            <p>Capture real-time chemical reactions directly through your browser microphone with one click.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="clinical-card">
            <h4>Audio File Analysis</h4>
            <p>Upload saved WAV, MP3, OGG, or M4A experiment clips for rapid acoustic classification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        """
        <div class="clinical-card">
            <h4>Spoken Accessibility</h4>
            <p>High-contrast visual cards paired with automatic text-to-speech playback for visually impaired learners.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )