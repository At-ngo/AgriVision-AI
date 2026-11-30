"""Unit tests for app.model_loader module (ModelManager, Architecture Builder, Fallback)."""

import os
from pathlib import Path
import pytest
import torch
import torch.nn as nn

from app.config import settings
from app.model_loader import (
    ModelManager,
    build_rgb_architecture,
    get_model_manager,
)
from app.schemas import PredictionData


def test_singleton_model_manager():
    """Kiểm tra mẫu thiết kế Singleton của ModelManager."""
    manager1 = get_model_manager()
    manager2 = get_model_manager()
    assert manager1 is manager2


def test_build_rgb_architecture_resnet18():
    """Kiểm tra xây dựng kiến trúc ResNet-18."""
    net = build_rgb_architecture("resnet18", num_classes=3)
    assert isinstance(net, nn.Module)
    dummy_x = torch.randn(2, 3, 224, 224)
    out = net(dummy_x)
    assert out.shape == (2, 3)


def test_build_rgb_architecture_resnet34():
    """Kiểm tra xây dựng kiến trúc ResNet-34."""
    net = build_rgb_architecture("resnet34", num_classes=3)
    assert isinstance(net, nn.Module)
    dummy_x = torch.randn(1, 3, 224, 224)
    out = net(dummy_x)
    assert out.shape == (1, 3)


def test_build_rgb_architecture_efficientnet():
    """Kiểm tra xây dựng kiến trúc EfficientNet-B0."""
    net = build_rgb_architecture("efficientnet_b0", num_classes=3)
    assert isinstance(net, nn.Module)
    dummy_x = torch.randn(1, 3, 224, 224)
    out = net(dummy_x)
    assert out.shape == (1, 3)


def test_fallback_to_mock_mode_when_file_not_found(monkeypatch):
    """Khi file weights không tồn tại, tự động chuyển về Mock Mode không sập server."""
    manager = get_model_manager()
    manager.weights_path = "non_existent_folder/non_existent_weights.pth"
    monkeypatch.setattr(settings, "MOCK_MODE", False)

    loaded = manager.load_model(force_reload=True)
    assert loaded is False
    assert manager.mock_mode is True
    assert manager.is_loaded is False

    # Suy luận vẫn hoạt động bình thường qua Mock Predict
    dummy_tensor = torch.randn(1, 3, 224, 224)
    pred = manager.predict(dummy_tensor)
    assert isinstance(pred, PredictionData)
    assert pred.prediction in ["Health", "Rust", "Other"]


def test_load_real_checkpoint_and_inference(tmp_path, monkeypatch):
    """Kiểm tra nạp file checkpoint PyTorch thực tế và suy luận thành công."""
    # 1. Tạo một mô hình nhỏ và lưu checkpoint thật
    temp_model = build_rgb_architecture("resnet18", num_classes=3)
    checkpoint_file = tmp_path / "test_model.pth"
    torch.save({"model_state_dict": temp_model.state_dict()}, checkpoint_file)

    # 2. Cấu hình manager nạp file checkpoint này
    manager = get_model_manager()
    manager.weights_path = str(checkpoint_file)
    manager.model_name = "resnet18"
    monkeypatch.setattr(settings, "MOCK_MODE", False)

    # 3. Nạp model
    loaded = manager.load_model(force_reload=True)
    assert loaded is True
    assert manager.is_loaded is True
    assert manager.mock_mode is False

    # 4. Chạy suy luận thật
    dummy_tensor = torch.randn(1, 3, 224, 224)
    pred = manager.predict(dummy_tensor)
    assert isinstance(pred, PredictionData)
    assert pred.prediction in ["Health", "Rust", "Other"]
    assert 0.0 <= pred.confidence <= 1.0
    assert pred.inference_time_ms > 0.0


def test_get_status_info():
    """Kiểm tra dictionary hiện trạng mô hình cho /health endpoint."""
    manager = get_model_manager()
    status = manager.get_status_info()
    assert "model_loaded" in status
    assert "device" in status
    assert "mock_mode" in status
    assert "active_model" in status


def test_unload_model():
    """Kiểm tra giải phóng mô hình và bộ nhớ."""
    manager = get_model_manager()
    manager.unload_model()
    assert manager.model is None
    assert manager.is_loaded is False
