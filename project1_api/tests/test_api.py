"""Integration and End-to-End API tests for FastAPI application (Task 6.1 & Phase 5)."""

import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image
import torch

from app.main import app
from app.config import settings
from app.model_loader import get_model_manager, build_rgb_architecture


@pytest.fixture
def client():
    """Tạo TestClient cho ứng dụng FastAPI."""
    with TestClient(app) as test_client:
        yield test_client


def create_image_file(format="JPEG", size=(250, 250), color=(120, 180, 90)) -> io.BytesIO:
    """Tạo buffer ảnh giả lập hợp lệ bằng PIL."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    buf.seek(0)
    return buf


# ==============================================================================
# Endpoint / (Root) & /docs
# ==============================================================================

def test_root_redirect(client):
    """Trang chủ chuyển hướng sang Swagger Docs."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code in [302, 307]
    assert response.headers["location"] == "/docs"


# ==============================================================================
# Endpoint /api/v1/health
# ==============================================================================

def test_health_check(client):
    """Kiểm tra endpoint /health trả về 200 OK và đúng schema."""
    response = client.get(f"{settings.API_V1_PREFIX}/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert "device" in data
    assert "mock_mode" in data
    assert "active_model" in data
    assert data["version"] == settings.APP_VERSION


# ==============================================================================
# Endpoint /api/v1/classes
# ==============================================================================

def test_get_classes(client):
    """Kiểm tra endpoint /classes trả về đủ 3 lớp bệnh."""
    response = client.get(f"{settings.API_V1_PREFIX}/classes")
    assert response.status_code == 200

    data = response.json()
    assert data["total"] == 3
    assert len(data["classes"]) == 3
    names = [c["name"] for c in data["classes"]]
    assert "Health" in names
    assert "Rust" in names
    assert "Other" in names


# ==============================================================================
# Endpoint /api/v1/predict - Thành Công (Success Cases)
# ==============================================================================

def test_predict_valid_jpeg_image(client):
    """Gửi ảnh JPEG hợp lệ -> Nhận kết quả chẩn đoán 200 OK."""
    img_buf = create_image_file(format="JPEG")
    files = {"file": ("leaf.jpg", img_buf, "image/jpeg")}

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 200

    body = response.json()
    assert body["success"] is True
    assert body["error"] is None
    assert body["data"] is not None

    data = body["data"]
    assert data["prediction"] in ["Health", "Rust", "Other"]
    assert 0.0 <= data["confidence"] <= 1.0
    assert "probabilities" in data
    assert len(data["probabilities"]) == 3
    assert "diagnosis" in data
    assert data["diagnosis"]["vi_name"] != ""
    assert data["diagnosis"]["severity"] in ["Low", "Medium", "High"]
    assert data["diagnosis"]["recommendation"] != ""
    assert data["inference_time_ms"] > 0.0


def test_predict_valid_png_image(client):
    """Gửi ảnh PNG hợp lệ -> Nhận kết quả chẩn đoán 200 OK."""
    img_buf = create_image_file(format="PNG")
    files = {"file": ("plant_leaf.png", img_buf, "image/png")}

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["prediction"] in ["Health", "Rust", "Other"]


# ==============================================================================
# Endpoint /api/v1/predict - Thất Bại & Ngoại Lệ (Failure Cases)
# ==============================================================================

def test_predict_invalid_extension(client):
    """Gửi tệp .txt -> Trả về lỗi 400 và format JSON chuẩn."""
    files = {"file": ("document.txt", io.BytesIO(b"Hello text"), "text/plain")}

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 400

    body = response.json()
    assert body["success"] is False
    assert body["data"] is None
    assert body["error"]["code"] == "INVALID_IMAGE_FORMAT"
    assert "Chỉ chấp nhận" in body["error"]["message"]


def test_predict_corrupted_image(client):
    """Gửi tệp bytes rác có đuôi .jpg -> Bắt lỗi 400 an toàn."""
    files = {"file": ("broken.jpg", io.BytesIO(b"not a real jpeg image data"), "image/jpeg")}

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 400

    body = response.json()
    assert body["success"] is False
    assert body["data"] is None
    assert body["error"]["code"] in ["INVALID_IMAGE_FORMAT", "CORRUPTED_IMAGE"]


def test_predict_empty_file(client):
    """Gửi tệp rỗng 0 bytes -> Bắt lỗi 400 EMPTY_FILE."""
    files = {"file": ("empty.jpg", io.BytesIO(b""), "image/jpeg")}

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 400

    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "EMPTY_FILE"


def test_predict_payload_too_large(client, monkeypatch):
    """Gửi tệp vượt quá giới hạn dung lượng -> Trả về lỗi 413."""
    monkeypatch.setattr(settings, "MAX_IMAGE_SIZE_MB", 1)
    large_buf = io.BytesIO(b"\xff\xd8\xff" + b"0" * (2 * 1024 * 1024))
    files = {"file": ("large.jpg", large_buf, "image/jpeg")}

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 413

    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"


# ==============================================================================
# Endpoint /api/v1/predict - Suy Luận Mô Hình Thật (Real Model Inference)
# ==============================================================================

def test_predict_real_model_inference(client, tmp_path, monkeypatch):
    """Kiểm tra chạy dự đoán với model thật được nạp trong bộ nhớ."""
    temp_model = build_rgb_architecture("resnet18", num_classes=3)
    ckpt_path = tmp_path / "saved_model.pth"
    torch.save({"model_state_dict": temp_model.state_dict()}, ckpt_path)

    manager = get_model_manager()
    manager.weights_path = str(ckpt_path)
    monkeypatch.setattr(settings, "MOCK_MODE", False)

    manager.load_model(force_reload=True)
    assert manager.is_loaded is True

    img_buf = create_image_file(format="JPEG")
    files = {"file": ("test.jpg", img_buf, "image/jpeg")}

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 200

    body = response.json()
    assert body["success"] is True
    assert body["data"]["prediction"] in ["Health", "Rust", "Other"]
    assert body["data"]["inference_time_ms"] > 0.0

    # Dọn dẹp trả về trạng thái mock mode
    manager.unload_model()
    manager.mock_mode = True
