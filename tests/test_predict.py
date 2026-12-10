
import pytest
from src.predict import predict_message


def test_empty_message():
    with pytest.raises(ValueError):
        predict_message("")


def test_whitespace_message():
    with pytest.raises(ValueError):
        predict_message("   ")
