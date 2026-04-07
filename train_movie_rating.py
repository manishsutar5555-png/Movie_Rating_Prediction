import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


TARGET_COL = "audience_rating"
DROP_COLUMNS = [
    "movie_title",
    "movie_info",
    "critics_consensus",
    "directors",
    "writers",
    "cast",
    "in_theaters_date",
    "on_streaming_date",
    "studio_name",
    "tomatometer_status",
    "genre",
]


def load_and_prepare_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="latin1")
    df.columns = df.columns.str.strip()
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not present in dataset.")

    # Keep rows where target exists; evaluate only on valid labels.
    df = df.dropna(subset=[TARGET_COL]).copy()
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    r2 = r2_score(y_true, y_pred)
    return {"mse": mse, "rmse": rmse, "mape_percent": mape, "r2": r2}


def train_and_compare(df: pd.DataFrame) -> tuple[dict, Pipeline, str]:
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor(X_train)

    model_registry = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
        ),
        "decision_tree": DecisionTreeRegressor(max_depth=5, random_state=42),
    }

    results = {}
    best_model_name = None
    best_rmse = float("inf")
    best_pipeline = None

    for model_name, model in model_registry.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        metrics = evaluate(y_test, preds)
        results[model_name] = metrics

        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_model_name = model_name
            best_pipeline = pipeline

    # Optional tuning for Decision Tree using notebook-inspired grid.
    dt_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", DecisionTreeRegressor(random_state=42)),
        ]
    )
    dt_param_grid = {
        "model__max_depth": [3, 5, 10, None],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": [None, "sqrt", "log2"],
    }
    dt_search = GridSearchCV(
        estimator=dt_pipeline,
        param_grid=dt_param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
    )
    dt_search.fit(X_train, y_train)
    dt_preds = dt_search.best_estimator_.predict(X_test)
    dt_metrics = evaluate(y_test, dt_preds)
    results["decision_tree_grid_search"] = dt_metrics

    if dt_metrics["rmse"] < best_rmse:
        best_model_name = "decision_tree_grid_search"
        best_pipeline = dt_search.best_estimator_

    return results, best_pipeline, best_model_name


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare models for audience_rating prediction."
    )
    parser.add_argument(
        "--data",
        default="Rotten_Tomatoes_Movies3.csv",
        help="Path to input CSV dataset.",
    )
    parser.add_argument(
        "--output-model",
        default="best_movie_rating_model.pkl",
        help="Path to save best trained pipeline.",
    )
    args = parser.parse_args()

    df = load_and_prepare_data(Path(args.data))
    results, best_model, best_name = train_and_compare(df)

    print("\nModel Evaluation (test set):")
    for model_name, metrics in results.items():
        print(
            f"- {model_name}: "
            f"RMSE={metrics['rmse']:.4f}, "
            f"R2={metrics['r2']:.4f}, "
            f"MAPE={metrics['mape_percent']:.2f}%"
        )

    joblib.dump(best_model, args.output_model)
    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {args.output_model}")


if __name__ == "__main__":
    main()
