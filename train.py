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
S3_KEY = "prepared/listings.csv"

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

    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

    target = "price"
    drop_cols = ["listing_id", "snapshot_date"]

    X = df.drop(columns=[target] + drop_cols).copy()
    y = df[target].copy()

    train_mask = df["snapshot_date"].dt.month == 3
    val_mask = df["snapshot_date"].dt.month == 6
    test_mask = df["snapshot_date"].dt.month == 9

    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_val, y_val = X.loc[val_mask], y.loc[val_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]

    print("train / validation / test:",
          len(X_train), len(X_val), len(X_test))

    assert len(X_train) + len(X_val) + len(X_test) == len(X)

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
            n_estimators=100, random_state=42, n_jobs=-1)),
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
    