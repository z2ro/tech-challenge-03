from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def model_root() -> Path:
    return Path("models")


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client
