"""Serving adapters for the same architectures and features used by training.

Only load trusted local checkpoints. Inference never downloads pretrained weights.
"""

from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import torch

from src.modules.spectral import CLASS_NAMES, chemometric_features, normalize_spectral


def build_rgb_model(name, device="cpu", dropout=0.3):
    from src.models.model import build_model

    aliases = {"convnexttiny": "convnext_tiny", "efficientnetb0": "efficientnet_b0"}
    name = name.lower().replace("-", "_")
    name = aliases.get(name.replace("_", ""), name)
    if name.startswith("resnet_"):
        name = name.replace("resnet_", "resnet", 1)
    cfg = SimpleNamespace(MODEL_NAME=name, NUM_CLASSES=3)
    return build_model(cfg, torch.device(device), pretrained=False, dropout_p=dropout)


class TorchPredictor:
    def __init__(self, path, model_name, device="cpu", image_size=224):
        from src.models.model import build_multimodal_model

        self.checkpoint_path = Path(path).resolve()
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
        metadata = checkpoint.get("serving", {})
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.multimodal = bool(checkpoint.get("is_multimodal", False) or "rgb_branch.0.weight" in state)
        self.device = torch.device(device)
        self.image_size = int(metadata.get("image_size", image_size))
        mapping = metadata.get("class_to_idx", checkpoint.get("class_to_idx"))
        self.classes = _classes(mapping) if mapping else list(CLASS_NAMES)
        name = metadata.get("model_name", model_name)
        dropout = float(metadata.get("dropout", 0.3))
        if any(key in state for key in ("fc.weight", "backbone.fc.weight")):
            dropout = 0.0
        if self.multimodal:
            cfg = SimpleNamespace(NUM_CLASSES=3, MODEL_NAME=name, RGB_PRETRAINED=False,
                                  FUSION_TYPE=metadata.get("fusion_type", "ss_cfnet"), DROPOUT_P=dropout)
            self.model = build_multimodal_model(cfg, self.device)
            self.name = f"SS-CFNet ({name})"
        else:
            self.model = build_rgb_model(name, self.device, dropout)
            # Older API checkpoints stored the unwrapped torchvision backbone.
            if not any(key.startswith("backbone.") for key in state):
                state = {"backbone." + key: value for key, value in state.items()}
            self.name = name
        # A mismatch must fail loading; serving random uninitialized layers is invalid.
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.modes = ["multimodal"] if self.multimodal else ["rgb"]
        self.warnings = []

    def _rgb_tensor(self, rgb):
        from PIL import Image
        from torchvision import transforms

        transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        return transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)

    def predict_proba(self, rgb, ms=None, hs=None):
        tensor = self._rgb_tensor(rgb)
        with torch.inference_mode():
            if not self.multimodal:
                output = torch.softmax(self.model(tensor), dim=1)
            else:
                hs_t = torch.from_numpy(normalize_spectral(hs)).unsqueeze(0).to(self.device)
                ms_t = torch.from_numpy(normalize_spectral(ms)).unsqueeze(0).to(self.device)
                outputs = []
                for axis in (None, 3, 2):
                    h, m, r = (hs_t, ms_t, tensor) if axis is None else (
                        torch.flip(hs_t, [axis]), torch.flip(ms_t, [axis]), torch.flip(tensor, [axis]))
                    outputs.append(torch.softmax(self.model(h, m, r), dim=1))
                output = sum(outputs) / 3
        return output.cpu().numpy()[0]


def _classes(mapping):
    if not isinstance(mapping, dict) or set(mapping) != set(CLASS_NAMES) or sorted(mapping.values()) != [0, 1, 2]:
        raise ValueError("Checkpoint class_to_idx must map Health/Other/Rust to indices 0..2")
    return sorted(mapping, key=mapping.get)


class HybridPredictor:
    def __init__(self, path, model_root, device="cpu", dl_path=None):
        self.checkpoint_path = Path(path).resolve()
        artifact = joblib.load(path)
        self.classes = _classes(artifact["class_to_idx"])
        self.svm, self.lr = artifact["svm_clf"], artifact["lr_clf"]
        for classifier in (self.svm, self.lr):
            if list(classifier.classes_) != [0, 1, 2] or classifier.n_features_in_ != 916:
                raise ValueError("Classifier indices or feature count do not match v6")
        self.weights = artifact["weights"]
        if set(self.weights) != {"dl", "svm", "lr"} or any(
            not np.isfinite(w) or w < 0 for w in self.weights.values()
        ) or not np.isclose(sum(self.weights.values()), 1):
            raise ValueError("Invalid ensemble weights")
        self.dl = None
        self.warnings = []
        candidate = Path(dl_path or artifact.get("dl_checkpoint", ""))
        if not candidate.is_absolute():
            candidate = Path(model_root) / candidate
        if candidate.is_file():
            self.dl = TorchPredictor(candidate, "resnet18", device)
            if not self.dl.multimodal or self.dl.classes != self.classes:
                raise ValueError("Hybrid DL checkpoint architecture or labels do not match")
        else:
            self.warnings.append("Thiếu checkpoint SS-CFNet; đang dùng SVM + Logistic Regression với trọng số chuẩn hóa lại. Chưa phải Hybrid v6 đầy đủ.")
        if self.dl is None and self.weights["svm"] + self.weights["lr"] <= 0:
            raise ValueError("No available ensemble component")
        self.name = "Hybrid Ensemble v6 · SS-CFNet + SVM + LR" if self.dl else "Spectral Ensemble · SVM + LR"
        self.modes = ["multimodal"]
        self.metrics = {key: float(artifact[key]) for key in ("val_acc", "val_f1", "oof_svm_acc") if key in artifact}

    def predict_proba(self, rgb, ms=None, hs=None):
        features, valid = chemometric_features(hs, ms, rgb.astype(np.float32) / 255.0)
        if not valid:
            if self.dl:
                return self.dl.predict_proba(rgb, ms, hs)
            raise ValueError("HS toàn số 0; cần checkpoint SS-CFNet để dùng cơ chế zero-HS fallback.")
        p = self.weights["svm"] * self.svm.predict_proba(features[None])[0]
        p += self.weights["lr"] * self.lr.predict_proba(features[None])[0]
        if self.dl:
            p += self.weights["dl"] * self.dl.predict_proba(rgb, ms, hs)
        return p / p.sum()


def load_predictor(path, model_root, model_name="resnet18", device="cpu", image_size=224, dl_path=None):
    path = Path(path)
    if path.suffix == ".joblib":
        return HybridPredictor(path, model_root, device, dl_path)
    return TorchPredictor(path, model_name, device, image_size)
