import pandas as pd
import pytest
from fastapi.testclient import TestClient
from src import app as api


def test_predict_loads_pipeline_and_returns_price(monkeypatch, trained_pipeline, saved_pipeline, listing):
    monkeypatch.setattr(api, "MODEL_PATH", saved_pipeline)
    expected_price = trained_pipeline.predict(pd.DataFrame([listing]))[0]

    with TestClient(api.app) as client:
        response = client.post("/predict", json=listing)
        invalid_response = client.post("/predict", json={**listing, "accommodates": 0})

    assert response.status_code == 200
    assert response.json()["predicted_price"] == pytest.approx(expected_price)
    assert response.json()["model_version"] == api.MODEL_VERSION
    assert invalid_response.status_code == 422
