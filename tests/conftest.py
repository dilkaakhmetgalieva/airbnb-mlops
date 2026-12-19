import pandas as pd
import pytest
from fastapi.testclient import TestClient

from train import prepare_data, make_pipeline, save_pipeline
from api import create_app


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5, 6, 7, 8],
        "snapshot_date": ["2026-03-21"] * 4
        + ["2026-06-19"] * 2
        + ["2026-09-17"] * 2,
        "latitude": [51.51, 51.52, 51.53, 51.54,
                     51.51, 51.52, 51.53, 51.54],
        "longitude": [-0.12, -0.13, -0.14, -0.15,
                      -0.12, -0.13, -0.14, -0.15],
        "accommodates": [2, 4, 2, 3, 2, 4, 2, 3],
        "bathrooms": [1.0, 2.0, None, 1.0, 1.0, 2.0, 1.0, None],
        "bedrooms": [1.0, 2.0, 1.0, None, 1.0, 2.0, 1.0, 2.0],
        "beds": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
        "minimum_nights": [2.0, 3.0, 1.0, 2.0, 2.0, 3.0, 1.0, 2.0],
        "neighbourhood_cleansed": [
            "Westminster", "Camden", "Camden", "Westminster",
            "Westminster", "Camden", "Newham", "Camden",
        ],
        "property_type": ["Entire rental unit"] * 8,
        "room_type": ["Entire home/apt"] * 8,
        "price": [150.0, 220.0, 100.0, 180.0,
                  160.0, 230.0, 110.0, 190.0],
    })


@pytest.fixture
def fitted_pipeline(sample_data):
    X_train, _, _, y_train, _, _ = prepare_data(sample_data)

    model = make_pipeline(X_train, n_estimators=5)
    model.fit(X_train, y_train)

    return model


@pytest.fixture
def model_path(fitted_pipeline, tmp_path):
    path = tmp_path / "model.pkl"
    save_pipeline(fitted_pipeline, path)
    return path


@pytest.fixture
def client(model_path):
    with TestClient(create_app(model_path)) as test_client:
        yield test_client


@pytest.fixture
def valid_row():
    return {
        "latitude": 51.51,
        "longitude": -0.12,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2.0,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }
    