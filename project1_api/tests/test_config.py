"""Unit tests for app.config module."""

import os
from app.config import Settings, get_settings


def test_default_settings():
    """Kiểm tra các giá trị cấu hình mặc định."""
    config = Settings()
    assert config.HOST == "0.0.0.0"
    assert config.PORT == 8000
    assert config.MOCK_MODE is False
    assert config.DEVICE == "auto"
    assert config.MODEL_PATH.endswith("hybrid_ensemble_v6.joblib")
    assert "http://localhost:8501" in config.CORS_ORIGINS
    assert config.NUM_CLASSES == 3
    assert config.CLASS_NAMES == ["Health", "Other", "Rust"]


def test_custom_env_override(monkeypatch):
    """Kiểm tra ghi đè cấu hình từ biến môi trường."""
    monkeypatch.setenv("PORT", "9000")
    monkeypatch.setenv("MOCK_MODE", "false")
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("MODEL_PATH", "custom/path/model.pth")

    custom_config = Settings()
    assert custom_config.PORT == 9000
    assert custom_config.MOCK_MODE is False
    assert custom_config.DEVICE == "cpu"
    assert custom_config.MODEL_PATH == "custom/path/model.pth"
    assert custom_config.get_resolved_device() == "cpu"


def test_singleton_get_settings():
    """Kiểm tra hàm get_settings() trả về singleton được cache."""
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
