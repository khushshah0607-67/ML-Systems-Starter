from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib  # pyright: ignore[reportMissingTypeStubs]
import numpy as np


class BasePredictor(ABC):
    version: str = "0.1.0"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BasePredictor":
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok = True, parents = True)
        joblib.dump({"version": self.version, "predictor": self}, path) # pyright: ignore[reportUnknownMemberType]
    
    @classmethod
    def load(cls, path:Path) -> "BasePredictor":
        bundle: dict[str, Any] = joblib.load(path) # pyright: ignore[reportUnknownMemberType]
        predictor = bundle["predictor"]
        if not isinstance(predictor, BasePredictor):
            raise TypeError(f"Expected BasePredictor, got {type(predictor).__name__}")
        return predictor