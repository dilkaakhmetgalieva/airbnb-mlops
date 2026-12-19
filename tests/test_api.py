import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import create_app


def test_predict(client, valid_row, fitted_pipeline):
    response = client.post("/predict", json=valid_row)

    assert response.status_code == 200

    expected = fitted_pipeline.predict(pd.DataFrame([valid_row]))[0]

    assert response.json() == {
        "predicted_price": round(float(expected), 1)
    }


def test_missing_field(client, valid_row):
    data = valid_row.copy()
    data.pop("latitude")

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_invalid_type(client, valid_row):
    data = valid_row.copy()
    data["accommodates"] = "abc"

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_missing_model(tmp_path):
    model_path = tmp_path / "missing.pkl"

    with pytest.raises(FileNotFoundError):
        with TestClient(create_app(model_path)):
            pass