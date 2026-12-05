import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from src.airbnb_common import FEATURES


MODEL_PATH = Path(os.getenv("MODEL_PATH", str(Path(__file__).resolve().parents[1] / "model.pkl")))
MODEL_VERSION = "airbnb-rf-v1"


@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    yield
    app.state.model = None


app = FastAPI(title="Airbnb price API", lifespan=lifespan)


class AirbnbInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: FiniteFloat | None = Field(default=None, ge=0)
    bedrooms: FiniteFloat | None = Field(default=None, ge=0)
    beds: FiniteFloat | None = Field(default=None, ge=0)
    minimum_nights: FiniteFloat | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class PredictionOutput(BaseModel):
    predicted_price: float
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.model is not None}


@app.get("/model")
def model_info():
    return {"version": MODEL_VERSION, "features": FEATURES}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: AirbnbInput):
    frame = pd.DataFrame([data.model_dump()], columns=FEATURES)
    prediction = app.state.model.predict(frame)[0]
    return {"predicted_price": float(prediction), "model_version": MODEL_VERSION}
