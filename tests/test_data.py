from io import BytesIO
from unittest.mock import patch

import pandas as pd

from train import read_s3_csv, prepare_data


def test_read_s3_csv(sample_data):
    csv_data = sample_data.to_csv(index=False).encode("utf-8")

    with patch("train.boto3.client") as mock_client:
        mock_s3 = mock_client.return_value
        mock_s3.get_object.return_value = {
            "Body": BytesIO(csv_data)
        }

        result = read_s3_csv("test-bucket", "listings.csv")

        mock_s3.get_object.assert_called_once_with(
            Bucket="test-bucket",
            Key="listings.csv",
        )

    pd.testing.assert_frame_equal(result, sample_data)


def test_prepare_features(sample_data):
    X_train, X_val, X_test, _, _, _ = prepare_data(sample_data)

    expected_columns = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
        "neighbourhood_cleansed",
        "property_type",
        "room_type",
    ]

    for X in [X_train, X_val, X_test]:
        assert X.columns.tolist() == expected_columns


def test_temporal_split(sample_data):
    X_train, X_val, X_test, y_train, y_val, y_test = (
        prepare_data(sample_data)
    )

    assert len(X_train) == 4
    assert len(X_val) == 2
    assert len(X_test) == 2

    assert y_train.tolist() == [150.0, 220.0, 100.0, 180.0]
    assert y_val.tolist() == [160.0, 230.0]
    assert y_test.tolist() == [110.0, 190.0]


def test_input_unchanged(sample_data):
    original = sample_data.copy(deep=True)

    prepare_data(sample_data)

    pd.testing.assert_frame_equal(sample_data, original)