"""Each test owns its model manager; default API fixtures use explicit mock mode."""

import pytest

from app.config import settings
from app.model_loader import ModelManager


@pytest.fixture(autouse=True)
def isolate_model_manager(monkeypatch):
    ModelManager._instance = None
    monkeypatch.setattr(settings, "MOCK_MODE", True)
    monkeypatch.setattr(settings, "RGB_MODEL_PATH", "")
    yield
    if ModelManager._instance is not None:
        ModelManager._instance.unload_model()
    ModelManager._instance = None
