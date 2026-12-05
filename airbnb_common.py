import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_pipeline():
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, NUMERIC_FEATURES),
        ("category", categorical_pipeline, CATEGORICAL_FEATURES),
    ], remainder="drop")

    return Pipeline([
        ("prepare", preprocessor),
        ("model", TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        )),
    ])
