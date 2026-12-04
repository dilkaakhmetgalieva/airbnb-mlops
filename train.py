import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/train.csv"

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    region_name="ru-central1",
)


def read_s3_csv(bucket, key):
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def main():
    df = read_s3_csv(S3_BUCKET, S3_KEY)
    print("Размер:", df.shape)

    target = "price"
    drop_cols = ["listing_id", "snapshot_date"]

    X = df.drop(columns=[target] + drop_cols).copy()
    y = df[target].copy()

    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=42)
    print("train / validation / test:", len(X_train), len(X_val), len(X_test))

    numeric_columns = X.select_dtypes(include="number").columns.tolist()
    category_columns = X.select_dtypes(exclude="number").columns.tolist()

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

    final_pipeline = Pipeline([
        ("prepare", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=100, max_depth=20, min_samples_leaf=3,
            random_state=42, n_jobs=-1)),
    ])
    final_pipeline.fit(X_train, y_train)

    for name, features, answers in [("validation", X_val, y_val), ("test", X_test, y_test)]:
        pred = final_pipeline.predict(features)
        print(f"{name}: MAE={mean_absolute_error(answers, pred):.3f} "
              f"RMSE={np.sqrt(mean_squared_error(answers, pred)):.3f} "
              f"R2={r2_score(answers, pred):.3f}")

    artifact_dir = Path("artifacts")
    artifact_dir.mkdir(exist_ok=True)
    model_path = artifact_dir / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(final_pipeline, file)
    print("Модель сохранена:", model_path)


if __name__ == "__main__":
    main()
    