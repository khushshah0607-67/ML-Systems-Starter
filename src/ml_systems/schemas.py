from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    features: list[float] = Field(..., min_length = 1, description = "Ordered numeric feature vector")

class PredictResponse(BaseModel):
    prediction: float
    model_version: str
