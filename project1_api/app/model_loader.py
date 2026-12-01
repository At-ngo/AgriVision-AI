"""Model lifecycle and dispatch to project3_model's serving code."""

import logging
from pathlib import Path
import time

import torch

from app import model_bridge
from app.config import API_ROOT, MODEL_ROOT, settings
from app.predict import mock_predict, postprocess_output
from src.inference import build_rgb_model, load_predictor

logger = logging.getLogger(__name__)


def build_rgb_architecture(model_name="resnet18", num_classes=3, dropout=0.3):
    if num_classes != 3:
        raise ValueError("This project serves exactly three classes")
    return build_rgb_model(model_name, dropout=dropout)


def resolve_checkpoint(path):
    path = Path(path)
    if path.is_absolute():
        return path
    for candidate in (API_ROOT / path, MODEL_ROOT / path, API_ROOT.parent / path):
        if candidate.is_file():
            return candidate
    return API_ROOT / path


class ModelManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.weights_path = settings.MODEL_PATH
        self.model_name = settings.MODEL_NAME
        self.device_name = settings.get_resolved_device()
        self.device = torch.device(self.device_name)
        self.model = None
        self.engines = {}
        self.is_loaded = False
        self.mock_mode = settings.MOCK_MODE
        self.warnings = []

    def load_model(self, force_reload=False):
        if self.is_loaded and not force_reload:
            return True
        self.unload_model()
        self.warnings = []
        self.mock_mode = settings.MOCK_MODE
        if self.mock_mode:
            self.model_name = "API Mock · kiểm thử kết nối"
            return False
        candidates = [(self.weights_path, settings.MODEL_NAME)]
        if settings.RGB_MODEL_PATH:
            candidates.append((settings.RGB_MODEL_PATH, settings.RGB_MODEL_NAME))
        for path, name in candidates:
            try:
                engine = load_predictor(resolve_checkpoint(path), MODEL_ROOT, name,
                                        self.device_name, settings.INPUT_IMAGE_SIZE,
                                        settings.DL_CHECKPOINT_PATH or None)
                for mode in engine.modes:
                    self.engines[mode] = engine
                self.warnings.extend(engine.warnings)
            except Exception as exc:
                logger.exception("Cannot load checkpoint %s", path)
                self.warnings.append(f"Không nạp được {Path(path).name}: {exc}")
        self.is_loaded = bool(self.engines)
        self.model = next(iter(self.engines.values()), None)
        self.model_name = self.model.name if self.model else "Chưa có mô hình khả dụng"
        return self.is_loaded

    @property
    def supported_modes(self):
        return [mode for mode in ("rgb", "multimodal") if self.mock_mode or mode in self.engines]

    def predict_files(self, rgb, mode="rgb", ms=None, hs=None):
        if mode not in self.supported_modes:
            raise ValueError(f"Máy chủ chưa có checkpoint hỗ trợ chế độ {mode}.")
        if self.mock_mode:
            result = mock_predict()
            result.mock_mode = True
            result.model_name = "API Mock · kiểm thử kết nối"
        else:
            engine = self.engines[mode]
            start = time.perf_counter()
            probabilities = engine.predict_proba(rgb, ms, hs)
            result = postprocess_output(probabilities, (time.perf_counter() - start) * 1000,
                                        is_probabilities=True, class_names=engine.classes)
            result.model_name = engine.name
            result.warnings = list(engine.warnings)
        result.mode = mode
        return result

    def predict(self, image_tensor):
        """Compatibility for callers holding normalized RGB tensors."""
        if self.mock_mode:
            return mock_predict()
        engine = self.engines.get("rgb")
        if engine is None:
            raise ValueError("RGB model unavailable")
        start = time.perf_counter()
        with torch.inference_mode():
            logits = engine.model(image_tensor.to(self.device))
        result = postprocess_output(logits, (time.perf_counter() - start) * 1000,
                                    class_names=engine.classes)
        result.model_name = engine.name
        return result

    def unload_model(self):
        self.model = None
        self.engines = {}
        self.is_loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_status_info(self):
        return dict(model_loaded=self.is_loaded, mock_mode=self.mock_mode,
                    active_model=self.model_name, device=self.device_name,
                    supported_modes=self.supported_modes, warnings=self.warnings,
                    model_kind="mock" if self.mock_mode else ("real" if self.is_loaded else "unavailable"))


def get_model_manager():
    return ModelManager()
