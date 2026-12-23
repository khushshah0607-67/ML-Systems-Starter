from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request

from ml_systems.config import settings
from ml_systems.models.base import BasePredictor
from ml_systems.schemas import PredictRequest, PredictResponse


@asynccontextmanager 
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    model_path = settings.model_path
    if model_path.exists():
        app.state.predictor = BasePredictor.load(model_path)
    else:
        app.state.predictor = None
    yield


app = FastAPI(title = "ML Systems Starter", lifespan = lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "env": settings.app_env}


@app.get("/ready")
def ready(request: Request) -> dict[str, Any]:
    predictor: BasePredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code = 503, detail = "Model artifact not loaded")
    else:
        return {"status": "ready", "model_version": predictor.version}


@app.post("/predict", response_model = PredictResponse)
def predict(request: Request, payload: PredictRequest) -> PredictResponse:
    predictor: BasePredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded")
    
    X = np.asarray([payload.features], dtype = np.float64)
    preds = predictor.predict(X)
    return PredictResponse(prediction = float(preds[0]), model_version = predictor.version)