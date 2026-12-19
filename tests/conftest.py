import json
import pickle
from pathlib import Path
import pandas as pd
import pytest
from src.airbnb_common import build_pipeline


@pytest.fixture
def listing():
    path = Path(__file__).resolve().parents[1] / "request.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def trained_pipeline(listing):
    features = pd.DataFrame([
        {**listing, "accommodates": guests, "bedrooms": bedrooms}
        for guests, bedrooms in [(1, 1), (2, 1), (3, 2), (4, None), (5, 2), (6, 3)]
    ])
    prices = [80, 110, 140, 180, 225, 270]
    pipeline = build_pipeline()
    pipeline.set_params(
        model__regressor__n_estimators=5,
        model__regressor__n_jobs=1,
    )
    return pipeline.fit(features, prices)


@pytest.fixture
def saved_pipeline(trained_pipeline, tmp_path):
    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(trained_pipeline, file)
    return model_path
