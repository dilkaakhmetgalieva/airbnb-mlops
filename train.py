
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/listings.csv"


def read_s3_csv(bucket, key):
    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def prepare_data(df):
    df = df.copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

    target = "price"
    drop_cols = ["listing_id", "snapshot_date"]

    X = df.drop(columns=[target] + drop_cols).copy()
    y = df[target].copy()

    train_mask = df["snapshot_date"].dt.to_period("M") == "2026-03"
    val_mask = df["snapshot_date"].dt.to_period("M") == "2026-06"
    test_mask = df["snapshot_date"].dt.to_period("M") == "2026-09"

    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_val, y_val = X.loc[val_mask], y.loc[val_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]

    assert len(X_train) + len(X_val) + len(X_test) == len(X)

    return X_train, X_val, X_test, y_train, y_val, y_test


def make_pipeline(X_train, n_estimators=100, max_depth=None,
                  min_samples_leaf=1, random_state=42, n_jobs=-1):

    numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
    category_columns = X_train.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric_columns),
        ("category", categorical_pipeline, category_columns),
    ], remainder="drop")

    return Pipeline([
        ("prepare", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=n_jobs,
        )),
    ])


def calculate_metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_pipeline(model, model_path):
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with model_path.open("wb") as file:
        pickle.dump(model, file)


def load_pipeline(model_path):
    with Path(model_path).open("rb") as file:
        return pickle.load(file)


def main():
    df = read_s3_csv(S3_BUCKET, S3_KEY)
    print("Размер:", df.shape)

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(df)

    print("train / validation / test:",
          len(X_train), len(X_val), len(X_test))

    final_pipeline = make_pipeline(X_train)
    final_pipeline.fit(X_train, y_train)

    for name, features, answers in [
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        pred = final_pipeline.predict(features)
        metrics = calculate_metrics(answers, pred)

        print(f"{name}: MAE={metrics['mae']:.3f} "
              f"RMSE={metrics['rmse']:.3f} "
              f"R2={metrics['r2']:.3f}")

    model_path = Path("artifacts") / "model.pkl"
    save_pipeline(final_pipeline, model_path)
    print("Модель сохранена:", model_path)


if __name__ == "__main__":
    main()

    