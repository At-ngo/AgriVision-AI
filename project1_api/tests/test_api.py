"""Integration and End-to-End API tests for FastAPI application (UAV HS -> MS + RGB -> Model)."""

import io
import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient
import torch

from app.main import app
from app.config import settings
from app.model_loader import get_model_manager
from src.models.model import SSCFNetClassifier


@pytest.fixture
def client():
    """Tạo TestClient cho ứng dụng FastAPI."""
    with TestClient(app) as test_client:
        yield test_client


def create_hs_npy_file(shape=(125, 32, 32), dtype=np.uint16) -> io.BytesIO:
    """Tạo buffer siêu phổ HS .npy hợp lệ từ cảm biến UAV."""
    rng = np.random.default_rng(42)
    arr = rng.integers(100, 4096, shape, dtype=np.uint16) if dtype == np.uint16 else rng.uniform(0.1, 1.0, shape).astype(dtype)
    buf = io.BytesIO()
    np.save(buf, arr)
    buf.seek(0)
    return buf


def create_hs_tiff_file(shape=(32, 32, 125), dtype=np.uint16) -> io.BytesIO:
    """Tạo buffer GeoTIFF siêu phổ HS .tif hợp lệ từ cảm biến UAV."""
    rng = np.random.default_rng(42)
    arr = rng.integers(100, 4096, shape, dtype=dtype)
    buf = io.BytesIO()
    tifffile.imwrite(buf, arr, photometric="minisblack")
    buf.seek(0)
    return buf


def create_uav_hs_upload(filename="leaf.tif", shape=(32, 32, 125), buf=None, mime="image/tiff"):
    """Tạo payload multipart đầu vào duy nhất 'hs' từ cảm biến UAV."""
    if buf is None:
        buf = create_hs_tiff_file(shape=shape) if filename.endswith((".tif", ".tiff")) else create_hs_npy_file(shape=shape)
    return {"hs": (filename, buf, mime)}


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
# Endpoint /api/v1/predict - Thành Công (32x32 & 64x64 UAV HS)
# ==============================================================================

def test_predict_valid_hs_32x32_tiff(client):
    """Gửi 1 tệp HS 32x32x125 .tif -> Tự động nâng lên 64x64 tạo MS & RGB rồi nhận diện 200 OK."""
    files = create_uav_hs_upload(filename="leaf_32.tif", shape=(32, 32, 125))

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 200

    body = response.json()
    assert body["success"] is True
    assert body["error"] is None
    assert body["data"] is not None

    data = body["data"]
    assert data["mode"] == "multimodal"
    assert data["prediction"] in ["Health", "Rust", "Other"]
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["probabilities"]) == 3
    assert data["diagnosis"]["vi_name"] != ""
    assert data["diagnosis"]["severity"] in ["Low", "Medium", "High"]
    assert data["inference_time_ms"] > 0.0
    assert data["preprocessing"]["input_hs_shape"] == [125, 32, 32]
    assert data["preprocessing"]["pipeline_route"] == "32x32_upscale_ms_rgb_keep_hs32"
    assert data["preprocessing"]["hs_model_shape"] == [125, 32, 32]
    assert data["preprocessing"]["ms_shape"] == [5, 64, 64]
    assert data["preprocessing"]["rgb_shape"] == [64, 64, 3]


def test_predict_valid_hs_64x64_npy(client):
    """Gửi 1 tệp HS 64x64x125 .npy -> Tạo trực tiếp MS & RGB 64x64 rồi nén HS về 32x32."""
    files = create_uav_hs_upload(filename="uav_patch_64.npy", shape=(125, 64, 64))

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    data = body["data"]
    assert data["mode"] == "multimodal"
    assert data["prediction"] in ["Health", "Rust", "Other"]
    assert data["preprocessing"]["input_hs_shape"] == [125, 64, 64]
    assert data["preprocessing"]["pipeline_route"] == "64x64_direct_ms_rgb_compress_hs32"
    assert data["preprocessing"]["hs_model_shape"] == [125, 32, 32]
    assert data["preprocessing"]["ms_shape"] == [5, 64, 64]
    assert data["preprocessing"]["rgb_shape"] == [64, 64, 3]


# ==============================================================================
# Endpoint /api/v1/predict - Thất Bại & Ngoại Lệ (Failure Cases)
# ==============================================================================

def test_predict_requires_hs_input(client):
    """Không gửi trường 'hs' -> Trả về lỗi 400 MISSING_HS_INPUT."""
    response = client.post(f"{settings.API_V1_PREFIX}/predict", files={})
    assert response.status_code == 400

    body = response.json()
    assert body["success"] is False
    assert body["data"] is None
    assert body["error"]["code"] == "MISSING_HS_INPUT"


def test_predict_invalid_extension(client):
    """Gửi tệp .txt -> Trả về lỗi 400 INVALID_SPECTRAL_DATA."""
    files = create_uav_hs_upload(
        filename="document.txt",
        buf=io.BytesIO(b"Hello text"),
        mime="text/plain",
    )

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 400

    body = response.json()
    assert body["success"] is False
    assert body["data"] is None
    assert body["error"]["code"] == "INVALID_SPECTRAL_DATA"


def test_predict_corrupted_hs_file(client):
    """Gửi tệp bytes rác có đuôi .tif -> Bắt lỗi 400 an toàn."""
    files = create_uav_hs_upload(
        filename="broken.tif",
        buf=io.BytesIO(b"not a real tiff spectral cube"),
        mime="image/tiff",
    )

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 400

    body = response.json()
    assert body["success"] is False
    assert body["data"] is None
    assert body["error"]["code"] == "INVALID_SPECTRAL_DATA"


def test_predict_empty_file(client):
    """Gửi tệp rỗng 0 bytes -> Bắt lỗi 400 EMPTY_FILE."""
    files = create_uav_hs_upload(
        filename="empty.tif",
        buf=io.BytesIO(b""),
        mime="image/tiff",
    )

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 400

    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "EMPTY_FILE"


def test_predict_payload_too_large(client, monkeypatch):
    """Gửi tệp vượt quá giới hạn dung lượng -> Trả về lỗi 413."""
    monkeypatch.setattr(settings, "MAX_SPECTRAL_SIZE_MB", 1)
    large_buf = io.BytesIO(b"0" * (2 * 1024 * 1024))
    files = create_uav_hs_upload(
        filename="large.tif",
        buf=large_buf,
        mime="image/tiff",
    )

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 413

    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"


# ==============================================================================
# Endpoint /api/v1/predict - Suy Luận Mô Hình Thật (Real Model Inference)
# ==============================================================================

@pytest.mark.parametrize(
    "in_shape,expected_route",
    [
        ((32, 32, 125), "32x32_upscale_ms_rgb_keep_hs32"),
        ((64, 64, 125), "64x64_direct_ms_rgb_compress_hs32"),
    ],
)
def test_predict_real_model_inference(client, tmp_path, monkeypatch, in_shape, expected_route):
    """Kiểm tra chạy dự đoán với model multimodal thật cho cả ảnh UAV HS 32x32 và 64x64."""
    temp_model = SSCFNetClassifier(rgb_pretrained=False)
    ckpt_path = tmp_path / "saved_multimodal.pth"
    torch.save(
        {
            "model_state_dict": temp_model.state_dict(),
            "is_multimodal": True,
            "serving": {
                "model_name": "resnet18",
                "class_to_idx": {"Health": 0, "Other": 1, "Rust": 2},
            },
        },
        ckpt_path,
    )

    manager = get_model_manager()
    manager.weights_path = str(ckpt_path)
    monkeypatch.setattr(settings, "MOCK_MODE", False)

    manager.load_model(force_reload=True)
    assert manager.is_loaded is True

    files = create_uav_hs_upload(filename="test.tif", shape=in_shape)

    response = client.post(f"{settings.API_V1_PREFIX}/predict", files=files)
    assert response.status_code == 200

    body = response.json()
    assert body["success"] is True
    assert body["data"]["mode"] == "multimodal"
    assert body["data"]["prediction"] in ["Health", "Rust", "Other"]
    assert body["data"]["inference_time_ms"] > 0.0
    assert body["data"]["preprocessing"]["pipeline_route"] == expected_route
    assert body["data"]["preprocessing"]["hs_model_shape"] == [125, 32, 32]
    assert body["data"]["preprocessing"]["ms_shape"] == [5, 64, 64]
    assert body["data"]["preprocessing"]["rgb_shape"] == [64, 64, 3]

    # Dọn dẹp trả về trạng thái mock mode
    manager.unload_model()
    manager.mock_mode = True
