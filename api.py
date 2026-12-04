import pickle

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

with open("artifacts/model.pkl", "rb") as file:
    model = pickle.load(file)

app = FastAPI()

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

@app.post("/predict")
def predict(listing: Listing):
    data = pd.DataFrame([listing.model_dump()])
    price = model.predict(data)[0]
    return {"predicted_price": round(float(price), 1)}