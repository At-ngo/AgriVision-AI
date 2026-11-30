"""
AgriVision-AI Model Loader & Life-cycle Manager.
Quản lý nạp mô hình học sâu theo mẫu thiết kế Singleton và tối ưu hóa bộ nhớ GPU/RAM.
Tuân thủ Task 4.1 theo tài liệu project1_api/PLAN.md.
"""

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
from torchvision import models

from app.config import settings
from app.predict import mock_predict, postprocess_output
from app.schemas import PredictionData

# Thiết lập Logger chuyên dụng cho Model Engine
logger = logging.getLogger("agrivision.model_loader")
logging.basicConfig(level=logging.INFO)


def build_rgb_architecture(
    model_name: str = "resnet18",
    num_classes: int = 3,
    dropout: float = 0.3,
) -> nn.Module:
    """
    Khởi tạo kiến trúc mạng nơ-ron RGB tương thích chuẩn với project3_model của Phát.
    Hỗ trợ: resnet18, resnet34, resnet50, efficientnet_b0.
    """
    name = model_name.lower().replace("-", "").replace("_", "")

    if "resnet18" in name:
        net = models.resnet18(weights=None)
        in_features = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        return net
    elif "resnet34" in name:
        net = models.resnet34(weights=None)
        in_features = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        return net
    elif "resnet50" in name:
        net = models.resnet50(weights=None)
        in_features = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        return net
    elif "efficientnet" in name:
        net = models.efficientnet_b0(weights=None)
        in_features = net.classifier[1].in_features
        net.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        return net
    else:
        # Mặc định an toàn fallback về ResNet-18
        logger.warning(f"Kiến trúc '{model_name}' chưa đăng ký rõ, fallback về ResNet-18 chuẩn.")
        net = models.resnet18(weights=None)
        in_features = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        return net


class ModelManager:
    """
    Singleton Class quản lý vòng đời của mô hình AI.
    - Nạp model một lần duy nhất lúc khởi động server (startup lifespan).
    - Tự động nhận diện phần cứng GPU (CUDA) và CPU.
    - Fallback thông minh sang Mock Mode nếu chưa có file checkpoint weights.
    - Giải phóng bộ nhớ GPU khi tắt server.
    """

    _instance: Optional["ModelManager"] = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._initialized = True
        self.model: Optional[nn.Module] = None
        self.is_loaded: bool = False
        self.mock_mode: bool = settings.MOCK_MODE
        self.model_name: str = settings.MODEL_NAME
        self.weights_path: str = settings.MODEL_PATH

        # Thiết lập thiết bị tính toán (CUDA nếu có, ngược lại CPU)
        resolved_device_str = settings.get_resolved_device()
        self.device: torch.device = torch.device(resolved_device_str)
        self.device_name: str = resolved_device_str

        logger.info(
            f"[ModelManager] Khởi tạo Engine: Thiết bị={self.device_name.upper()}, "
            f"Mock Mode mặc định={self.mock_mode}, Model={self.model_name}"
        )

    def load_model(self, force_reload: bool = False) -> bool:
        """
        Nạp mô hình học sâu vào bộ nhớ.

        Nếu cờ MOCK_MODE=True hoặc không tìm thấy file checkpoint:
        Tự động kích hoạt chế độ Mock Mode mà KHÔNG làm sập server.

        Returns:
            bool: True nếu nạp được model thật, False nếu chạy ở Mock Mode.
        """
        if self.is_loaded and not force_reload:
            logger.info("[ModelManager] Model đã được nạp sẵn trong bộ nhớ.")
            return True

        # Nếu cấu hình chỉ định rõ chạy Mock Mode từ trước
        if settings.MOCK_MODE:
            logger.info("[ModelManager] Hệ thống được cấu hình chạy ở chế độ MOCK_MODE=True.")
            self.mock_mode = True
            self.is_loaded = False
            return False

        # Kiểm tra sự tồn tại của file weights checkpoint
        model_file = Path(self.weights_path)
        if not model_file.is_absolute():
            # Thử tìm tương đối từ project1_api hoặc gốc workspace
            candidates = [
                model_file,
                Path("project1_api") / model_file,
                Path(__file__).parent.parent / model_file,
                Path(__file__).parent.parent.parent / "project3_model" / "AI-for-Agriculture-2026" / "checkpoints" / model_file.name,
            ]
            found_path = None
            for p in candidates:
                if p.exists() and p.is_file():
                    found_path = p
                    break
            model_file = found_path if found_path else model_file

        if not model_file or not Path(model_file).exists():
            logger.warning(
                f"[ModelManager] ⚠️ KHÔNG TÌM THẤY file weights tại '{self.weights_path}'. "
                "Cơ chế Fallback thông minh: Tự động kích hoạt MOCK_MODE để máy chủ tiếp tục phục vụ giao diện."
            )
            self.mock_mode = True
            self.is_loaded = False
            return False

        # Tiến hành nạp mô hình từ checkpoint
        try:
            logger.info(f"[ModelManager] Đang nạp trọng số từ checkpoint: {model_file} lên {self.device_name}...")
            
            # 1. Hỗ trợ TorchScript (.pt)
            if str(model_file).endswith(".pt") and not str(model_file).endswith(".pth"):
                self.model = torch.jit.load(str(model_file), map_location=self.device)
                self.model.eval()
                self.is_loaded = True
                self.mock_mode = False
                logger.info("[ModelManager] Nạp thành công mô hình TorchScript độc lập.")
                return True

            # 2. Hỗ trợ Checkpoint PyTorch (.pth)
            checkpoint = torch.load(str(model_file), map_location=self.device, weights_only=False)

            # Khởi tạo khung kiến trúc
            model_instance = build_rgb_architecture(
                model_name=self.model_name,
                num_classes=settings.NUM_CLASSES,
            )

            # Trích xuất state_dict nếu bị gói trong dict
            if isinstance(checkpoint, dict):
                if "model_state_dict" in checkpoint:
                    state_dict = checkpoint["model_state_dict"]
                elif "state_dict" in checkpoint:
                    state_dict = checkpoint["state_dict"]
                elif "model" in checkpoint:
                    state_dict = checkpoint["model"]
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint

            # Chuẩn hóa tiền tố keys (nếu train bằng DataParallel hoặc wrapper)
            cleaned_state_dict = {}
            for k, v in state_dict.items():
                new_key = k
                if new_key.startswith("module."):
                    new_key = new_key[7:]
                cleaned_state_dict[new_key] = v

            model_instance.load_state_dict(cleaned_state_dict, strict=False)
            model_instance.to(self.device)
            model_instance.eval()

            self.model = model_instance
            self.is_loaded = True
            self.mock_mode = False
            logger.info(f"[ModelManager] ✅ Nạp mô hình PyTorch thành công ({self.model_name}) lên {self.device_name}.")
            return True

        except Exception as e:
            logger.error(
                f"[ModelManager] ❌ Lỗi xảy ra khi nạp file checkpoint: {str(e)}. "
                "Tự động kích hoạt Mock Mode để bảo vệ tính liên tục của server."
            )
            self.mock_mode = True
            self.is_loaded = False
            self.model = None
            return False

    def predict(self, image_tensor: torch.Tensor) -> PredictionData:
        """
        Thực hiện suy luận phân loại bệnh từ Tensor ảnh đầu vào.

        Nếu đang ở Mock Mode hoặc model chưa nạp:
            Gọi hàm mock_predict() sinh dữ liệu hợp lệ.
        Nếu model thật đã nạp:
            Chạy mô hình với torch.inference_mode(), đo độ trễ và trả về PredictionData.
        """
        if self.mock_mode or not self.is_loaded or self.model is None:
            return mock_predict()

        start_time = time.perf_counter()

        with torch.inference_mode():
            input_tensor = image_tensor.to(self.device)
            raw_logits = self.model(input_tensor)

        inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        return postprocess_output(
            logits_or_probs=raw_logits,
            inference_time_ms=inference_time_ms,
            is_probabilities=False,
        )

    def unload_model(self) -> None:
        """Giải phóng mô hình khỏi bộ nhớ GPU/RAM khi tắt server."""
        if self.model is not None:
            del self.model
            self.model = None
        self.is_loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("[ModelManager] Đã giải phóng tài nguyên mô hình và GPU cache.")

    def get_status_info(self) -> Dict[str, Any]:
        """Trả về dictionary thông tin hiện trạng mô hình để phục vụ endpoint /health."""
        return {
            "model_loaded": self.is_loaded,
            "device": self.device_name,
            "mock_mode": self.mock_mode,
            "active_model": self.model_name,
        }


# Getter Singleton toàn cục
def get_model_manager() -> ModelManager:
    """Singleton getter trả về đối tượng ModelManager duy nhất."""
    return ModelManager()
