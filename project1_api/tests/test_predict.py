"""Unit tests for app.predict module (Preprocessing, Postprocessing, Mock Predict)."""

import io
import pytest
import torch
import numpy as np
from PIL import Image

from app.predict import (
    validate_image,
    preprocess_image,
    postprocess_output,
    mock_predict,
    ImageValidationError,
    IDX_TO_CLASS,
    CLASS_TO_IDX,
)
from app.schemas import PredictionData, PlantClass


def create_sample_image_bytes(format="JPEG", size=(300, 300), color=(100, 150, 200)) -> bytes:
    """Tạo bytes ảnh giả lập hợp lệ bằng PIL."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


# ==============================================================================
# Tests for validate_image
# ==============================================================================

def test_validate_image_valid_jpeg():
    """Ảnh JPEG hợp lệ vượt qua bước kiểm tra."""
    data = create_sample_image_bytes(format="JPEG")
    validate_image(data)  # Không ném ngoại lệ


def test_validate_image_valid_png():
    """Ảnh PNG hợp lệ vượt qua bước kiểm tra."""
    data = create_sample_image_bytes(format="PNG")
    validate_image(data)  # Không ném ngoại lệ


def test_validate_image_empty_file():
    """Tệp rỗng phải ném ImageValidationError mã EMPTY_FILE."""
    with pytest.raises(ImageValidationError) as exc_info:
        validate_image(b"")
    assert exc_info.value.code == "EMPTY_FILE"


def test_validate_image_invalid_format():
    """Tệp văn bản hoặc không đúng header ảnh phải ném INVALID_IMAGE_FORMAT."""
    fake_txt = b"This is a text file, not an image!"
    with pytest.raises(ImageValidationError) as exc_info:
        validate_image(fake_txt)
    assert exc_info.value.code == "INVALID_IMAGE_FORMAT"


def test_validate_image_corrupted_image():
    """Tệp có magic bytes PNG nhưng nội dung hỏng phải ném CORRUPTED_IMAGE."""
    corrupted_png = b"\x89PNG\r\n\x1a\n" + b"random broken garbage data"
    with pytest.raises(ImageValidationError) as exc_info:
        validate_image(corrupted_png)
    assert exc_info.value.code == "CORRUPTED_IMAGE"


def test_validate_image_payload_too_large(monkeypatch):
    """Tệp vượt quá kích thước MAX_IMAGE_SIZE_MB phải ném PAYLOAD_TOO_LARGE."""
    from app.config import settings
    # Giả lập giới hạn 1MB
    monkeypatch.setattr(settings, "MAX_IMAGE_SIZE_MB", 1)
    large_bytes = b"\xff\xd8\xff" + b"0" * (2 * 1024 * 1024)  # 2MB
    with pytest.raises(ImageValidationError) as exc_info:
        validate_image(large_bytes)
    assert exc_info.value.code == "PAYLOAD_TOO_LARGE"


# ==============================================================================
# Tests for preprocess_image
# ==============================================================================

def test_preprocess_image_output_shape_and_type():
    """Kiểm tra shape và kiểu dữ liệu tensor sau khi tiền xử lý."""
    data = create_sample_image_bytes(format="JPEG", size=(400, 500))
    tensor = preprocess_image(data, target_size=224)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32


def test_preprocess_image_normalization_range():
    """Kiểm tra tensor đã được chuẩn hóa ImageNet (không còn ở dải [0, 255])."""
    data = create_sample_image_bytes(format="PNG", size=(250, 250), color=(255, 255, 255))
    tensor = preprocess_image(data, target_size=224)

    # Ảnh trắng tinh (1.0) sau chuẩn hóa ImageNet (1 - 0.485) / 0.229 ≈ 2.24
    assert tensor.max() > 1.0
    assert tensor.min() < 3.0


# ==============================================================================
# Tests for postprocess_output
# ==============================================================================

def test_postprocess_output_logits_rust():
    """Logits cao nhất tại index 2 -> Dự đoán Rust."""
    # Index 0: Health, Index 1: Other, Index 2: Rust
    logits = torch.tensor([[0.5, 0.2, 5.0]])
    result = postprocess_output(logits, inference_time_ms=25.4)

    assert isinstance(result, PredictionData)
    assert result.prediction == "Rust"
    assert result.confidence > 0.9
    assert result.probabilities["Rust"] > 0.9
    assert result.diagnosis.vi_name == "Bệnh rỉ sắt"
    assert result.diagnosis.severity == "High"
    assert result.inference_time_ms == 25.4


def test_postprocess_output_logits_health():
    """Logits cao nhất tại index 0 -> Dự đoán Health."""
    logits = torch.tensor([[4.0, 0.1, 0.3]])
    result = postprocess_output(logits, inference_time_ms=18.0)

    assert result.prediction == "Health"
    assert result.confidence > 0.9
    assert result.diagnosis.vi_name == "Cây khỏe mạnh"
    assert result.diagnosis.severity == "Low"


def test_postprocess_output_numpy_input():
    """Hỗ trợ mảng numpy đầu vào."""
    arr = np.array([0.1, 3.5, 0.2])  # index 1 là Other
    result = postprocess_output(arr)
    assert result.prediction == "Other"
    assert result.diagnosis.vi_name == "Bệnh khác / Tổn thương"


def test_class_mapping_alignment():
    """Xác minh bảng mapping nhãn khớp với định nghĩa bài toán."""
    assert IDX_TO_CLASS[0] == "Health"
    assert IDX_TO_CLASS[1] == "Other"
    assert IDX_TO_CLASS[2] == "Rust"


# ==============================================================================
# Tests for mock_predict
# ==============================================================================

def test_mock_predict_valid_schema():
    """Hàm mock_predict phải trả về PredictionData chuẩn xác."""
    res = mock_predict(seed=42)

    assert isinstance(res, PredictionData)
    assert res.prediction in ["Health", "Rust", "Other"]
    assert 0.0 <= res.confidence <= 1.0
    assert len(res.probabilities) == 3
    assert abs(sum(res.probabilities.values()) - 1.0) < 0.01
    assert res.diagnosis.vi_name != ""
    assert res.inference_time_ms > 0.0
