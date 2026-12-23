import numpy as np
import pytest

from ml_systems.models.base import BasePredictor


class DummyMeanPredictor(BasePredictor):
    version = "test-0.1.0"
    def __init__(self) -> None:
        self.mean_: float = 0.0


    def fit(self, X:np.ndarray, y:np.ndarray) -> "DummyMeanPredictor":
        self.mean_ = float(np.mean(y))
        return self


    def predict(self, X:np.ndarray) -> np.ndarray:
        return np.full(shape = (len(X),), fill_value = self.mean_, dtype = np.float64)


@pytest.fixture
def dummy_predictor() -> DummyMeanPredictor:
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([10.0, 20.0, 30.0])
    return DummyMeanPredictor().fit(X, y)