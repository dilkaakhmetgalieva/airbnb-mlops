from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from train import (
    S3_BUCKET,
    S3_KEY,
    read_s3_csv,
    prepare_data,
    make_pipeline,
)


def main():
    load_dotenv()

    df = read_s3_csv(S3_BUCKET, S3_KEY)
    X_train, X_val, X_test, y_train, _, _ = prepare_data(df)

    model = make_pipeline(X_train)
    model.fit(X_train, y_train)

    baseline = pd.DataFrame({
        "predicted_price": model.predict(X_val)
    })

    new = pd.DataFrame({
        "predicted_price": model.predict(X_test)
    })

    output_dir = Path("predictions")
    output_dir.mkdir(exist_ok=True)

    baseline.to_csv(output_dir / "baseline.csv", index=False)
    new.to_csv(output_dir / "new.csv", index=False)

    print("Baseline:", baseline.shape)
    print("New:", new.shape)


if __name__ == "__main__":
    main()