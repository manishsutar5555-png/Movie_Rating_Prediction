# Movie Rating Prediction Project

This project trains machine learning models to predict `audience_rating` from Rotten Tomatoes movie features.

## What is included

- `train_movie_rating.py`: end-to-end training pipeline
- `requirements.txt`: Python dependencies
- `frontend/`: animated UI (HTML/CSS/JS)
- Output model file (after run): `best_movie_rating_model.pkl`

## Dataset

Place the dataset in this folder with the name:

- `Rotten_Tomatoes_Movies3.csv`

Or pass a custom path with `--data`.

## Setup

```bash
pip install -r requirements.txt
```

## Run training

```bash
python train_movie_rating.py --data Rotten_Tomatoes_Movies3.csv --output-model best_movie_rating_model.pkl
```

## What the script does

- Loads and cleans dataset columns
- Drops high-text columns used in notebook
- Splits data into train/test
- Builds preprocessing for numeric and categorical features
- Trains and compares:
  - Linear Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
  - Decision Tree Regressor
  - Decision Tree with GridSearchCV tuning
- Reports RMSE, R2, and MAPE
- Saves the best model pipeline using `joblib`

## Frontend (animated background)

Open `frontend/index.html` in your browser.

- Includes animated gradient/blob background
- Includes a basic movie input form
- Displays an estimated audience rating on submit

Note: current frontend prediction is a demo formula. If you want, I can connect it to a real backend API that uses `best_movie_rating_model.pkl`.
