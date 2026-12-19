import pickle
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: Optional[float] = None
    bedrooms: Optional[float] = None
    beds: Optional[float] = None
    minimum_nights: Optional[float] = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


def create_app(model_path="artifacts/model.pkl"):

    @asynccontextmanager
    async def lifespan(app):
        with open(model_path, "rb") as file:
            app.state.model = pickle.load(file)
        yield

    app = FastAPI(lifespan=lifespan)

    @app.post("/predict")
    def predict(listing: Listing):
        data = pd.DataFrame([listing.model_dump()])
        price = app.state.model.predict(data)[0]
        return {"predicted_price": round(float(price), 1)}

    return app


app = create_app()