# CPSC 6114 - Applied Machine Learning (Fall 2026)

## Final Project

**Group 6: ChemSound AI – An Accessible Chemistry Laboratory Assistant**

Group members: Andrew Dilworth, Michael Jenkins, Jan Silhavy
Additional contributor: Jitha Priya Kambhampati (app development) 

## Purpose/description

**ChemSound AI** is a supervised learning project designed to explore using audio from chemical reactions to predict the reaction intensity. This could potentially aid visually impaired individuals. Significant components of the project include: data collection, feature extraction, EDA, preprocessing, model training and hyperparameter tuning, performance evaluation, and app development. 

## Project Structure

* `app/`: Streamlit application
* `data/`: Raw audio files and processed datasets (excluded from version control)
* `models/`: Trained models (excluded from version control)
* `plots/`: Images generated during model evaluation (excluded from version control)
* `src/`: Python scripts for feature extraction, EDA, data preprocessing, model training, and performance evaluation

## Setup

1. Clone this repository

2. Insall ffmpeg (for feature extraction)

```bash
brew install ffmpeg
```

Note that Streamlit Community Cloud installs this from the `packages.txt` file.

3. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

4. Install required dependencies

```bash
pip install -r requirements.txt
```

## App Usage

1. Run locally:

```bash
streamlit run app/app.py
```

Or

2. Visit Streamlit Community Cloud deployment:

[https://chemsound-ai.streamlit.app/](https://chemsound-ai.streamlit.app/)
