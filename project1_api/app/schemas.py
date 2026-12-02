"""
AgriVision-AI API Pydantic Schemas.
Đặc tả Hợp đồng dữ liệu (API Contract) chuẩn Pydantic v2 cho Request & Response.
Tuân thủ tài liệu docs/system_architecture.md và project1_api/PLAN.md.
"""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class PlantClass(str, Enum):
    """3 Lớp chẩn đoán bệnh nông nghiệp mục tiêu."""
    HEALTH = "Health"
    RUST = "Rust"
    OTHER = "Other"


class SeverityLevel(str, Enum):
    """Mức độ nghiêm trọng của tình trạng lá."""
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


# ==============================================================================
# Health Check Schemas
# ==============================================================================

class HealthResponse(BaseModel):
    """Server readiness and capabilities used by the frontend."""
    supported_modes: List[str] = Field(default_factory=list)
    class_names: List[str] = Field(default_factory=lambda: ["Health", "Other", "Rust"])
    max_image_size_mb: int = 10
    max_spectral_size_mb: int = 50
    warnings: List[str] = Field(default_factory=list)
    model_kind: str = "unavailable"
    """Schema phản hồi trạng thái hoạt động của hệ thống API."""
    status: str = Field(
        default="healthy",
        description="Trạng thái máy chủ (ví dụ: 'healthy', 'degraded')",
    )
    model_loaded: bool = Field(
        ...,
        description="Trạng thái mô hình học sâu đã nạp vào RAM/GPU hay chưa",
    )
    device: str = Field(
        ...,
        description="Thiết bị phần cứng đang phục vụ suy luận ('cuda' hoặc 'cpu')",
    )
    mock_mode: bool = Field(
        default=False,
        description="Cờ báo hiệu server đang chạy chế độ giả lập hay mô hình thực",
    )
    active_model: str = Field(
        default="ConvNeXt-Tiny",
        description="Tên kiến trúc mô hình đang hoạt động",
    )
    version: str = Field(
        default="1.0.0",
        description="Phiên bản API hiện hành",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "device": "cuda",
                "mock_mode": False,
                "active_model": "ConvNeXt-Tiny",
                "version": "1.0.0",
            }
        }
    )


# ==============================================================================
# Class Info Schemas
# ==============================================================================

class ClassItem(BaseModel):
    """Thông tin định danh và mô tả của từng lớp bệnh."""
    name: str = Field(
        ...,
        description="Tên định danh tiếng Anh (Health, Rust, Other)",
    )
    vi_name: str = Field(
        ...,
        description="Tên định danh tiếng Việt chuẩn nông học",
    )
    description: str = Field(
        ...,
        description="Mô tả đặc điểm nhận dạng và triệu chứng trên lá",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "Rust",
                "vi_name": "Bệnh rỉ sắt",
                "description": "Bệnh do nấm gây ra, xuất hiện các mụn đốm màu vàng cam hoặc nâu đỏ như gỉ sắt trên mặt lá.",
            }
        }
    )


class ClassInfoResponse(BaseModel):
    """Phản hồi danh sách toàn bộ các lớp mà mô hình có khả năng nhận diện."""
    classes: List[ClassItem] = Field(
        ...,
        description="Danh sách các lớp bệnh được mô hình hỗ trợ",
    )
    total: int = Field(
        default=3,
        description="Tổng số lượng lớp",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "classes": [
                    {
                        "name": "Health",
                        "vi_name": "Cây khỏe mạnh",
                        "description": "Lá cây phát triển bình thường, màu xanh tươi, không có triệu chứng nấm bệnh.",
                    },
                    {
                        "name": "Rust",
                        "vi_name": "Bệnh rỉ sắt",
                        "description": "Xuất hiện các đốm bột màu vàng cam hoặc nâu đỏ như gỉ sắt trên phiến lá.",
                    },
                    {
                        "name": "Other",
                        "vi_name": "Bệnh khác / Tổn thương",
                        "description": "Lá bị tổn thương cơ học, sâu cắn hoặc các dạng bệnh thực vật khác.",
                    },
                ],
                "total": 3,
            }
        }
    )


# ==============================================================================
# Prediction & Diagnosis Schemas
# ==============================================================================

class DiagnosisDetail(BaseModel):
    """Thông tin chẩn đoán chuyên sâu và khuyến nghị canh tác nông nghiệp."""
    vi_name: str = Field(
        ...,
        description="Tên bệnh dịch sang tiếng Việt",
    )
    severity: str = Field(
        ...,
        description="Mức độ nghiêm trọng của bệnh: 'Low', 'Medium', hoặc 'High'",
    )
    recommendation: str = Field(
        ...,
        description="Khuyến nghị kỹ thuật xử lý, canh tác và danh mục thuốc đề xuất",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "vi_name": "Bệnh rỉ sắt",
                "severity": "High",
                "recommendation": "Cần cách ly cây nhiễm bệnh, phun thuốc diệt nấm nhóm Triazole hoặc Mancozeb theo liều lượng khuyến nghị.",
            }
        }
    )


class PreprocessingInfo(BaseModel):
    """Thông tin chi tiết bước tiền xử lý tự động từ ảnh cảm biến UAV HS sang MS + RGB."""
    input_hs_shape: List[int] = Field(
        ...,
        description="Kích thước khối HS đầu vào từ cảm biến (C, H, W)",
    )
    pipeline_route: str = Field(
        ...,
        description="Nhánh xử lý không gian đã áp dụng (ví dụ: 64x64_direct_ms_rgb_compress_hs32 hoặc 32x32_upscale_ms_rgb_keep_hs32)",
    )
    hs_model_shape: List[int] = Field(
        ...,
        description="Kích thước khối HS sau chuẩn hóa đưa vào mô hình (125, 32, 32)",
    )
    ms_shape: List[int] = Field(
        ...,
        description="Kích thước khối đa phổ MS được tạo tự động (5, 64, 64)",
    )
    rgb_shape: List[int] = Field(
        ...,
        description="Kích thước ảnh màu chuẩn RGB được tạo tự động (64, 64, 3)",
    )


class PredictionData(BaseModel):
    """A prediction with the serving model and its explicit simulation flag."""
    model_name: str = ""
    mock_mode: bool = False
    mode: str = "multimodal"
    warnings: List[str] = Field(default_factory=list)
    preprocessing: Optional[PreprocessingInfo] = Field(
        default=None,
        description="Thông tin bước tiền xử lý tự động HS -> MS + RGB",
    )
    """Cấu trúc dữ liệu chi tiết của kết quả chẩn đoán."""
    prediction: str = Field(
        ...,
        description="Nhãn dự đoán cao nhất (Health | Rust | Other)",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Độ tin cậy của nhãn dự đoán (0.0 đến 1.0)",
    )
    probabilities: Dict[str, float] = Field(
        ...,
        description="Phân phối xác suất của toàn bộ 3 lớp (tổng xác suất xấp xỉ 1.0)",
    )
    diagnosis: DiagnosisDetail = Field(
        ...,
        description="Thông tin chẩn đoán và hướng dẫn canh tác cho người nông dân",
    )
    inference_time_ms: float = Field(
        ...,
        ge=0.0,
        description="Thời gian suy luận tính bằng mili-giây (latency)",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "prediction": "Rust",
                "confidence": 0.9425,
                "probabilities": {
                    "Health": 0.0215,
                    "Rust": 0.9425,
                    "Other": 0.0360,
                },
                "diagnosis": {
                    "vi_name": "Bệnh rỉ sắt",
                    "severity": "High",
                    "recommendation": "Cần cách ly cây nhiễm bệnh, phun thuốc diệt nấm nhóm Triazole hoặc Mancozeb theo liều lượng khuyến nghị.",
                },
                "inference_time_ms": 42.8,
            }
        }
    )


class ErrorDetail(BaseModel):
    """Chi tiết lỗi chuẩn hóa trả về cho Frontend UI."""
    code: str = Field(
        ...,
        description="Mã lỗi hệ thống (ví dụ: INVALID_IMAGE_FORMAT, IMAGE_TOO_LARGE, INFERENCE_ERROR)",
    )
    message: str = Field(
        ...,
        description="Thông điệp lỗi chi tiết bằng tiếng Việt cho người dùng",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "code": "INVALID_IMAGE_FORMAT",
                "message": "Chỉ chấp nhận định dạng ảnh JPG, JPEG hoặc PNG.",
            }
        }
    )


class PredictResponse(BaseModel):
    """
    Schema phản hồi chung chuẩn hóa cho Endpoint /api/v1/predict.
    Đảm bảo tính nhất quán tuyệt đối giữa Frontend và Backend.
    """
    success: bool = Field(
        ...,
        description="Cờ báo hiệu thành công (True) hoặc thất bại (False)",
    )
    data: Optional[PredictionData] = Field(
        default=None,
        description="Dữ liệu chẩn đoán khi success=True, null nếu có lỗi",
    )
    error: Optional[ErrorDetail] = Field(
        default=None,
        description="Thông tin lỗi khi success=False, null nếu thành công",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "success": True,
                "data": {
                    "prediction": "Rust",
                    "confidence": 0.9425,
                    "probabilities": {
                        "Health": 0.0215,
                        "Rust": 0.9425,
                        "Other": 0.0360,
                    },
                    "diagnosis": {
                        "vi_name": "Bệnh rỉ sắt",
                        "severity": "High",
                        "recommendation": "Cần cách ly cây nhiễm bệnh, phun thuốc diệt nấm nhóm Triazole hoặc Mancozeb theo liều lượng khuyến nghị.",
                    },
                    "inference_time_ms": 42.8,
                },
                "error": None,
            }
        }
    )


# ==============================================================================
# Hằng số Tri thức Nông nghiệp (Agri Knowledge Base)
# ==============================================================================

DEFAULT_DIAGNOSIS_MAP: Dict[str, DiagnosisDetail] = {
    PlantClass.HEALTH.value: DiagnosisDetail(
        vi_name="Cây khỏe mạnh",
        severity=SeverityLevel.LOW.value,
        recommendation="Cây sinh trưởng tốt, không có dấu hiệu bệnh hại. Duy trì tưới nước, bón phân cân đối và kiểm tra vườn định kỳ.",
    ),
    PlantClass.RUST.value: DiagnosisDetail(
        vi_name="Bệnh rỉ sắt",
        severity=SeverityLevel.HIGH.value,
        recommendation="Cần cách ly cây nhiễm bệnh, tỉa bỏ cành lá bị nặng đem tiêu hủy. Phun thuốc diệt nấm chứa hoạt chất Hexaconazole, Mancozeb hoặc Triazole theo liều lượng khuyến nghị của cán bộ khuyến nông.",
    ),
    PlantClass.OTHER.value: DiagnosisDetail(
        vi_name="Bệnh khác / Tổn thương",
        severity=SeverityLevel.MEDIUM.value,
        recommendation="Lá cây có dấu hiệu bệnh khác hoặc vết thương cơ học/sâu chích hút. Đề xuất khảo sát thực địa kỹ hơn hoặc chụp lại ảnh cận cảnh mặt trước và sau lá.",
    ),
}

DEFAULT_CLASSES_INFO: List[ClassItem] = [
    ClassItem(
        name=PlantClass.HEALTH.value,
        vi_name="Cây khỏe mạnh",
        description="Lá cây phát triển bình thường, màu xanh tươi, phiến lá nguyên vẹn, không có vết nấm hay đốm hoại tử.",
    ),
    ClassItem(
        name=PlantClass.RUST.value,
        vi_name="Bệnh rỉ sắt",
        description="Bệnh do nấm gây ra, xuất hiện các đốm mụn bột màu vàng cam hoặc nâu đỏ như gỉ sắt trên bề mặt lá, làm giảm khả năng quang hợp và rụng lá sớm.",
    ),
    ClassItem(
        name=PlantClass.OTHER.value,
        vi_name="Bệnh khác / Tổn thương cơ học",
        description="Các dạng bệnh lá thực vật khác hoặc vết rách, thủng do sâu bọ cắn phá, va quẹt vật lý hoặc thiếu hụt dinh dưỡng vi lượng.",
    ),
]
