"""API-backed analysis, history exports, and an isolated test fixture service."""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from hashlib import sha256
import json
from typing import Protocol
from uuid import uuid4

import numpy as np
import pandas as pd

from core.config import CLASSES, CLASS_LABELS, MODES
from core.data import AnalysisInput
from core.samples import sample_bundle
from core.api import ApiClient, ApiError


@dataclass
class AnalysisResult:
    id: str
    created_at: str
    fingerprint: str
    mode: str
    model: str
    predicted_class: str
    probabilities: dict[str, float]
    inputs: list[dict]
    origin: str
    is_demo: bool = True
    mock_mode: bool = False
    inference_time_ms: float = 0.0
    diagnosis: dict | None = None
    warnings: list[str] | None = None

    @property
    def confidence(self):
        return self.probabilities[self.predicted_class]

    def to_dict(self):
        return {**asdict(self), "confidence": self.confidence}


class AnalysisService(Protocol):
    def analyze(self, request: AnalysisInput) -> AnalysisResult: ...


class ApiAnalysisService:
    def __init__(self, client=None):
        self.client = client or ApiClient()

    def analyze(self, request):
        value = self.client.predict(request)
        try:
            probabilities = value["probabilities"]
            if set(probabilities) != set(CLASSES):
                raise ValueError
            probabilities = {name: float(probabilities[name]) for name in CLASSES}
            if any(not np.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values()) or not np.isclose(sum(probabilities.values()), 1, atol=.002):
                raise ValueError
            prediction = value["prediction"]
            if prediction not in CLASSES or probabilities[prediction] < max(probabilities.values()) - .0002:
                raise ValueError
            if not isinstance(value["mock_mode"], bool) or value["mode"] != request.mode or not value["model_name"]:
                raise ValueError
            if abs(float(value["confidence"]) - probabilities[prediction]) > .002:
                raise ValueError
            latency = float(value["inference_time_ms"])
            if not np.isfinite(latency) or latency < 0:
                raise ValueError
            if not isinstance(value["model_name"], str) or not isinstance(value.get("diagnosis"), dict):
                raise ValueError
            if not isinstance(value.get("warnings", []), list) or any(not isinstance(warning, str) for warning in value.get("warnings", [])):
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ApiError("Kết quả API không khớp hợp đồng dữ liệu. Vui lòng kiểm tra phiên bản backend.") from exc
        return AnalysisResult(
            id=uuid4().hex[:12], created_at=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
            fingerprint=request.fingerprint, mode=request.mode, model=value["model_name"],
            predicted_class=prediction, probabilities=probabilities,
            inputs=[file.metadata for file in request.files], origin=request.origin,
            is_demo=value["mock_mode"] or request.origin.startswith("sample:"),
            mock_mode=value["mock_mode"], inference_time_ms=latency,
            diagnosis=value.get("diagnosis"), warnings=value.get("warnings", []),
        )


@lru_cache(maxsize=2)
def _sample_winners(mode):
    return {sample_bundle(key, mode).fingerprint: CLASSES.index(label)
            for key, label in (("health", "Health"), ("rust", "Rust"), ("other", "Other"))}


class DemoAnalysisService:
    """Deterministic fixture for automated tests; never used by application views."""
    def analyze(self, request: AnalysisInput) -> AnalysisResult:
        # These probabilities demonstrate UI states. No image diagnosis occurs.
        seed = int(sha256(request.fingerprint.encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        winner = _sample_winners(request.mode).get(request.fingerprint, seed % 3)
        confidence = float(rng.uniform(.78, .96))
        remaining = rng.dirichlet([2, 2]) * (1 - confidence)
        probabilities = {}
        other = iter(remaining)
        for index, name in enumerate(CLASSES):
            probabilities[name] = confidence if index == winner else float(next(other))
        return AnalysisResult(
            id=uuid4().hex[:12],
            created_at=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
            fingerprint=request.fingerprint, mode=request.mode,
            model="RGB demo" if request.mode == "rgb" else "Late fusion demo",
            predicted_class=CLASSES[winner], probabilities=probabilities,
            inputs=[file.metadata for file in request.files], origin=request.origin,
        )


def result_json(result):
    return json.dumps(result.to_dict(), ensure_ascii=False, indent=2).encode("utf-8")


def history_frame(results):
    return pd.DataFrame([
        {"Mã lượt": r.id, "Thời gian (+07:00)": r.created_at,
         "Tệp RGB": r.inputs[0]["name"], "Chế độ": MODES[r.mode],
         "Lớp": r.predicted_class, "Diễn giải": CLASS_LABELS[r.predicted_class],
         "Độ tin cậy (%)": round(r.confidence * 100, 2),
         **{f"P({c})": r.probabilities[c] for c in CLASSES},
         "Mô hình": r.model, "Dữ liệu minh họa": r.is_demo, "API giả lập": r.mock_mode,
         "Suy luận (ms)": r.inference_time_ms}
        for r in results
    ], columns=["Mã lượt", "Thời gian (+07:00)", "Tệp RGB", "Chế độ", "Lớp", "Diễn giải",
                "Độ tin cậy (%)", *[f"P({c})" for c in CLASSES], "Mô hình", "Dữ liệu minh họa", "API giả lập", "Suy luận (ms)"])


def history_csv(results):
    frame = history_frame(results)
    # Uploaded filenames are untrusted spreadsheet text.
    for col in frame.select_dtypes(include="object").columns:
        frame[col] = frame[col].map(lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v)
    return frame.to_csv(index=False).encode("utf-8-sig")
