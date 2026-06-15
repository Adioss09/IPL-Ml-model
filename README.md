# IPL Match Prediction System

This project predicts the winner of IPL matches using machine learning models. It provides an interactive dashboard for users to input match details and view predictions.

## Features

- Predicts match winners based on historical IPL data.
- Uses multiple machine learning models (Random Forest, Decision Tree, SVM, Naive Bayes).
- Displays model comparison and accuracy metrics.
- Interactive dashboard built with Streamlit.

## Project Structure

- `main.py`: Preprocesses data and defines helper functions.
- `train_model.py`: Trains and saves machine learning models.
- `app.py`: Implements the Streamlit dashboard for predictions.
- `matches.csv` and `deliveries.csv`: IPL match data.
- `model.pkl`: Serialized machine learning model.
- `team_encoder.pkl` and `venue_encoder.pkl`: Encoders for categorical features.

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt