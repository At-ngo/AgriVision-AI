"""Unit tests for app.schemas module."""

import pytest
from pydantic import ValidationError
from app.schemas import (
    HealthResponse,
    DiagnosisDetail,
    PredictionData,
    ErrorDetail,
    PredictResponse,
    ClassItem,
    ClassInfoResponse,
    PlantClass,
    SeverityLevel,
    DEFAULT_DIAGNOSIS_MAP,
    DEFAULT_CLASSES_INFO,
)


def test_health_response_schema():
    """Kiểm tra schema HealthResponse theo API Contract."""
    health = HealthResponse(
        status="healthy",
        model_loaded=True,
        device="cuda",
        mock_mode=False,
        active_model="ConvNeXt-Tiny",
    )
    dumped = health.model_dump()
    assert dumped["status"] == "healthy"
    assert dumped["model_loaded"] is True
    assert dumped["device"] == "cuda"
    assert dumped["mock_mode"] is False
    assert dumped["active_model"] == "ConvNeXt-Tiny"


def test_diagnosis_detail_and_knowledge_base():
    """Kiểm tra tri thức nông nghiệp mặc định cho 3 lớp."""
    for class_name in [PlantClass.HEALTH.value, PlantClass.RUST.value, PlantClass.OTHER.value]:
        assert class_name in DEFAULT_DIAGNOSIS_MAP
        item = DEFAULT_DIAGNOSIS_MAP[class_name]
        assert isinstance(item, DiagnosisDetail)
        assert item.vi_name != ""
        assert item.severity in ["Low", "Medium", "High"]
        assert item.recommendation != ""


def test_prediction_data_validation():
    """Kiểm tra validation hợp lệ và biên độ của PredictionData."""
    data = PredictionData(
        prediction="Rust",
        confidence=0.9425,
        probabilities={"Health": 0.0215, "Rust": 0.9425, "Other": 0.0360},
        diagnosis=DEFAULT_DIAGNOSIS_MAP["Rust"],
        inference_time_ms=42.8,
    )
    assert data.confidence == 0.9425
    assert data.probabilities["Rust"] == 0.9425

    # Confidence không được vượt quá 1.0
    with pytest.raises(ValidationError):
        PredictionData(
            prediction="Rust",
            confidence=1.5,
            probabilities={"Rust": 1.0},
            diagnosis=DEFAULT_DIAGNOSIS_MAP["Rust"],
            inference_time_ms=10.0,
        )

    # Confidence không được nhỏ hơn 0.0
    with pytest.raises(ValidationError):
        PredictionData(
            prediction="Rust",
            confidence=-0.1,
            probabilities={"Rust": 1.0},
            diagnosis=DEFAULT_DIAGNOSIS_MAP["Rust"],
            inference_time_ms=10.0,
        )


def test_predict_response_success_contract():
    """Kiểm tra cấu trúc thành công của PredictResponse đúng định dạng system_architecture.md."""
    resp = PredictResponse(
        success=True,
        data=PredictionData(
            prediction="Rust",
            confidence=0.9425,
            probabilities={"Health": 0.0215, "Rust": 0.9425, "Other": 0.0360},
            diagnosis=DEFAULT_DIAGNOSIS_MAP["Rust"],
            inference_time_ms=42.8,
        ),
        error=None,
    )
    dumped = resp.model_dump()
    assert dumped["success"] is True
    assert dumped["data"] is not None
    assert dumped["data"]["prediction"] == "Rust"
    assert dumped["data"]["diagnosis"]["vi_name"] == "Bệnh rỉ sắt"
    assert dumped["error"] is None


def test_predict_response_error_contract():
    """Kiểm tra cấu trúc lỗi của PredictResponse đúng định dạng system_architecture.md."""
    err = ErrorDetail(
        code="INVALID_IMAGE_FORMAT",
        message="Chỉ chấp nhận định dạng ảnh JPG, JPEG hoặc PNG.",
    )
    resp = PredictResponse(success=False, data=None, error=err)
    dumped = resp.model_dump()
    assert dumped["success"] is False
    assert dumped["data"] is None
    assert dumped["error"]["code"] == "INVALID_IMAGE_FORMAT"
    assert "Chỉ chấp nhận" in dumped["error"]["message"]


def test_class_info_response():
    """Kiểm tra danh sách 3 lớp bệnh trong ClassInfoResponse."""
    resp = ClassInfoResponse(classes=DEFAULT_CLASSES_INFO, total=len(DEFAULT_CLASSES_INFO))
    assert resp.total == 3
    assert len(resp.classes) == 3
    names = [c.name for c in resp.classes]
    assert names == ["Health", "Rust", "Other"]
