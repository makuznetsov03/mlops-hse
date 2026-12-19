import pickle
import numpy as np
import pandas as pd


def test_pipeline_handles_missing_values_and_new_category(trained_pipeline, listing):
    features = pd.DataFrame([
        listing,
        {**listing, "bedrooms": None, "room_type": "Unknown room type"},
    ])

    prepared = trained_pipeline.named_steps["prepare"].transform(features)
    predictions = trained_pipeline.predict(features)

    assert prepared.shape[0] == len(features)
    assert np.isfinite(prepared).all()
    assert predictions.shape == (len(features),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_saved_pipeline_preserves_predictions(trained_pipeline, saved_pipeline, listing):
    features = pd.DataFrame([listing, {**listing, "accommodates": 5, "bedrooms": 2}])
    with saved_pipeline.open("rb") as file:
        restored = pickle.load(file)

    np.testing.assert_allclose(restored.predict(features), trained_pipeline.predict(features))
