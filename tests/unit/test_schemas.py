import pytest
from pydantic import ValidationError

from ml_systems.schemas import PredictRequest


def test_valid_request() -> None:
    req = PredictRequest(features = [10, 20, 30])
    assert len(req.features) == 3

def test_empty_features_rejected() -> None:
    with pytest.raises(ValidationError):
        PredictRequest(features = [])