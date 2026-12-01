"""
AgriVision-AI Server Configuration Module.
Quản lý cấu hình tập trung bằng Pydantic BaseSettings theo chuẩn Pydantic v2.
"""

from functools import lru_cache
from pathlib import Path
from typing import List
import os

from pydantic_settings import BaseSettings, SettingsConfigDict

from pydantic import Field

API_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = API_ROOT.parent / "project3_model" / "AI-for-Agriculture-2026"


class Settings(BaseSettings):
    """Cấu hình toàn hệ thống cho Backend REST Service."""

    # Server Network Settings
    HOST: str = Field(default="0.0.0.0", description="IP Host lắng nghe của server")
    PORT: int = Field(default=8000, description="Cổng lắng nghe của server")
    DEBUG: bool = Field(default=False, validation_alias="AGRIVISION_DEBUG", description="Chế độ debug")

    # API Metadata
    APP_NAME: str = Field(default="AgriVision-AI API", description="Tên ứng dụng")
    APP_VERSION: str = Field(default="1.0.0", description="Phiên bản API")
    API_V1_PREFIX: str = Field(default="/api/v1", description="Tiền tố route API v1")

    # CORS Configurations
    CORS_ORIGINS: List[str] = Field(
        default=["http://localhost:8501", "http://127.0.0.1:8501"],
        description="Danh sách các domain được phép gọi API (CORS)",
    )

    # Model & Inference Settings
    MOCK_MODE: bool = Field(
        default=False,
        description="Chế độ giả lập suy luận (hữu ích khi chưa có weights model thực tế)",
    )
    DEVICE: str = Field(
        default="auto",
        description="Thiết bị tính toán cho suy luận: 'auto', 'cuda', hoặc 'cpu'",
    )
    MODEL_PATH: str = Field(
        default=str(MODEL_ROOT / "checkpoints" / "hybrid_ensemble_v6.joblib"),
        description="Đường dẫn đến file weights checkpoint của mô hình",
    )
    MODEL_NAME: str = Field(
        default="resnet18",
        description="Tên kiến trúc mô hình AI đang phục vụ",
    )
    NUM_CLASSES: int = Field(
        default=3,
        description="Số lượng lớp bài toán phân loại bệnh",
    )
    CLASS_NAMES: List[str] = Field(
        default=["Health", "Other", "Rust"],
        description="Danh sách nhãn lớp theo thứ tự index đầu ra",
    )

    # Image Processing & Upload Limits
    MAX_IMAGE_SIZE_MB: int = Field(
        default=10,
        description="Kích thước tối đa của ảnh upload (MB)",
    )
    ALLOWED_IMAGE_EXTENSIONS: List[str] = Field(
        default=[".jpg", ".jpeg", ".png"],
        description="Định dạng tệp ảnh cho phép",
    )
    INPUT_IMAGE_SIZE: int = Field(
        default=224,
        description="Kích thước ảnh vuông đầu vào cho mô hình (pixel)",
    )

    RGB_MODEL_PATH: str = ""
    RGB_MODEL_NAME: str = "resnet18_rgb"
    DL_CHECKPOINT_PATH: str = ""
    REPORTS_DIR: str = str(MODEL_ROOT / "outputs")
    MAX_SPECTRAL_SIZE_MB: int = Field(default=50, ge=1, le=128)
    MAX_ARRAY_BYTES: int = 128 * 1024 * 1024
    MAX_RGB_PIXELS: int = 24_000_000

    model_config = SettingsConfigDict(
        env_file=str(API_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    def get_resolved_device(self) -> str:
        """
        Xác định thiết bị suy luận thực tế (cuda hoặc cpu) dựa trên cấu hình DEVICE và phần cứng.
        """
        device_str = self.DEVICE.strip().lower()
        if device_str == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device_str


@lru_cache()
def get_settings() -> Settings:
    """Singleton getter cho cấu hình Settings được cache qua lru_cache."""
    return Settings()


# Instance dùng trực tiếp trên toàn ứng dụng
settings = get_settings()
