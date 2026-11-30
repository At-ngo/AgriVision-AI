"""
AgriVision-AI Server Configuration Module.
Quản lý cấu hình tập trung bằng Pydantic BaseSettings theo chuẩn Pydantic v2.
"""

from functools import lru_cache
from typing import List
import os

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
except ImportError:
    # Fallback dự phòng nếu chưa cài đặt pydantic-settings
    from pydantic import BaseSettings  # type: ignore
    SettingsConfigDict = None  # type: ignore

from pydantic import Field


class Settings(BaseSettings):
    """Cấu hình toàn hệ thống cho Backend REST Service."""

    # Server Network Settings
    HOST: str = Field(default="0.0.0.0", description="IP Host lắng nghe của server")
    PORT: int = Field(default=8000, description="Cổng lắng nghe của server")
    DEBUG: bool = Field(default=False, description="Chế độ debug")

    # API Metadata
    APP_NAME: str = Field(default="AgriVision-AI API", description="Tên ứng dụng")
    APP_VERSION: str = Field(default="1.0.0", description="Phiên bản API")
    API_V1_PREFIX: str = Field(default="/api/v1", description="Tiền tố route API v1")

    # CORS Configurations
    CORS_ORIGINS: List[str] = Field(
        default=["http://localhost:8501", "http://127.0.0.1:8501", "*"],
        description="Danh sách các domain được phép gọi API (CORS)",
    )

    # Model & Inference Settings
    MOCK_MODE: bool = Field(
        default=True,
        description="Chế độ giả lập suy luận (hữu ích khi chưa có weights model thực tế)",
    )
    DEVICE: str = Field(
        default="auto",
        description="Thiết bị tính toán cho suy luận: 'auto', 'cuda', hoặc 'cpu'",
    )
    MODEL_PATH: str = Field(
        default="models/best_model.pth",
        description="Đường dẫn đến file weights checkpoint của mô hình",
    )
    MODEL_NAME: str = Field(
        default="ConvNeXt-Tiny",
        description="Tên kiến trúc mô hình AI đang phục vụ",
    )
    NUM_CLASSES: int = Field(
        default=3,
        description="Số lượng lớp bài toán phân loại bệnh",
    )
    CLASS_NAMES: List[str] = Field(
        default=["Health", "Rust", "Other"],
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

    if SettingsConfigDict is not None:
        model_config = SettingsConfigDict(
            env_file=".env",
            env_file_encoding="utf-8",
            case_sensitive=False,
            extra="ignore",
        )
    else:
        class Config:
            env_file = ".env"
            env_file_encoding = "utf-8"
            case_sensitive = False
            extra = "ignore"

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
