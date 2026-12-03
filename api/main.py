import os
import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = os.getenv("MODEL_PATH", "/models/model.pkl")
state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_PATH, "rb") as f:
        state["model"] = pickle.load(f)
    yield


app = FastAPI(title="Airbnb price API", lifespan=lifespan)


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None}


@app.post("/predict")
def predict(listing: Listing):
    df = pd.DataFrame([listing.model_dump()])
    price = float(state["model"].predict(df)[0])
    return {"predicted_price": round(price, 2)}
