"""Exercise UI adapter -> multipart API -> the tracked, fitted project3 artifact."""

from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from app.config import MODEL_ROOT, settings
from app.main import app
from app.model_loader import get_model_manager
from app.predict import postprocess_output
from src.inference import HybridPredictor, TorchPredictor, build_rgb_model
from src.modules.spectral import MS_BAND_INDICES, as_chw, chemometric_features, preprocess_uav_hs

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project2_ui"))
from core.api import ApiClient, ApiError
from core.data import InputFile, decode_rgb, decode_spectral, preprocess_uav_hs as ui_preprocess_uav_hs, validate_bundle
from core.service import ApiAnalysisService, history_csv, result_json
from core.experiments import demo_artifacts, read_confusion, read_report


def bundle(zero_hs=False, spatial_size=32):
    rng = np.random.default_rng(42)
    array = rng.integers(100, 4096, (125, spatial_size, spatial_size), dtype=np.uint16)
    if zero_hs:
        array[:] = 0
    buffer = BytesIO()
    np.save(buffer, array)
    files = [decode_spectral(InputFile("leaf.npy", "HS", buffer.getvalue()))]
    return validate_bundle("multimodal", files)


def real_settings(monkeypatch):
    monkeypatch.setattr(settings, "MOCK_MODE", False)
    monkeypatch.setattr(settings, "MODEL_PATH", str(MODEL_ROOT / "checkpoints/hybrid_ensemble_v6.joblib"))


@pytest.mark.parametrize("spatial_size", [32, 64])
def test_real_checkpoint_end_to_end_and_exports(monkeypatch, spatial_size):
    real_settings(monkeypatch)
    request = bundle(spatial_size=spatial_size)
    with TestClient(app) as transport:
        client = ApiClient("http://testserver/api/v1", transport)
        status = client.status()["health"]
        assert status["model_loaded"] and not status["mock_mode"]
        assert status["supported_modes"] == ["multimodal"]
        result = ApiAnalysisService(client).analyze(request)
        engine = get_model_manager().engines["multimodal"]
        hs_32, ms_64, rgb_64 = preprocess_uav_hs(request.files[0].array)
        ui_hs_32, ui_ms_64, ui_rgb_64 = ui_preprocess_uav_hs(request.files[0].array)
        np.testing.assert_array_equal(hs_32, ui_hs_32)
        np.testing.assert_array_equal(ms_64, ui_ms_64)
        np.testing.assert_array_equal(rgb_64, ui_rgb_64)
        if spatial_size == 64:
            np.testing.assert_array_equal(ms_64, request.files[0].array[list(MS_BAND_INDICES)])
        direct = engine.predict_proba(rgb_64, ms_64, hs_32)
        for index, name in enumerate(engine.classes):
            assert result.probabilities[name] == pytest.approx(direct[index], abs=2e-4)
        assert not result.is_demo and not result.mock_mode
        assert result.model == engine.name
        assert result.inference_time_ms > 0
        assert result.diagnosis["vi_name"]
        assert b'"mock_mode": false' in result_json(result)
        assert history_csv([result]).startswith(b"\xef\xbb\xbf")
        assert client.experiments()["checkpoint_metrics"]["val_acc"] == pytest.approx(.7333333333)


def test_unavailable_rgb_and_zero_hs_never_return_mock(monkeypatch, tmp_path):
    real_settings(monkeypatch)
    # Test the missing-DL fallback independently of local downloaded checkpoints.
    monkeypatch.setattr(settings, 'DL_CHECKPOINT_PATH', str(tmp_path / 'missing_dl.pth'))
    rgb_buf = BytesIO()
    Image.new("RGB", (64, 64), (64, 160, 90)).save(rgb_buf, "PNG")
    rgb_only = validate_bundle("rgb", [decode_rgb(InputFile("leaf.png", "RGB", rgb_buf.getvalue()))])
    with TestClient(app) as transport:
        client = ApiClient("http://testserver/api/v1", transport)
        with pytest.raises(ApiError, match="HS"):
            client.predict(rgb_only)
        with pytest.raises(ApiError, match="HS"):
            client.predict(bundle(zero_hs=True))


def test_missing_model_reports_degraded_and_503(monkeypatch):
    real_settings(monkeypatch)
    monkeypatch.setattr(settings, "MODEL_PATH", "missing_model.pth")
    with TestClient(app) as transport:
        assert transport.get("/api/v1/health").json()["status"] == "degraded"
        hs_file = bundle().files[0]
        files = {"hs": (hs_file.source.name, hs_file.source.data)}
        response = transport.post("/api/v1/predict", files=files)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"


@pytest.mark.parametrize("problem", ["missing", "object", "oversized_header", "wrong_channels", "nonfinite", "tiny"])
def test_api_rejects_invalid_spectral_inputs(problem):
    if problem == "missing":
        files = {}
    else:
        data = BytesIO()
        if problem == "oversized_header":
            np.lib.format.write_array_header_1_0(data, dict(descr="<f8", fortran_order=False, shape=(125, 100000, 100000)))
        else:
            array = {"object": np.array([[["bad"]]], dtype=object),
                     "wrong_channels": np.ones((4, 32, 32)), "nonfinite": np.full((125, 4, 4), np.nan),
                     "tiny": np.ones((125, 1, 1))}.get(problem)
            np.save(data, array)
        files = {"hs": ("leaf.npy", data.getvalue())}
    with TestClient(app) as transport:
        response = transport.post("/api/v1/predict", files=files)
    assert response.status_code == 400
    assert response.json()["success"] is False


def test_reports_keep_run_identity_and_block_arbitrary_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPORTS_DIR", str(tmp_path))
    run = tmp_path / "experiment_1"
    run.mkdir()
    artifacts = demo_artifacts()
    for name, data in artifacts.items():
        if name.startswith("final_val"):
            name = name.replace("final_val", "hybrid_v6_val")
        (run / name).write_bytes(data)
    with TestClient(app) as transport:
        client = ApiClient("http://testserver/api/v1", transport)
        runs = client.experiments()["runs"]
        hybrid = next(run for run in runs if run["id"].endswith("|hybrid_v6_val"))
        # No training history is implicitly attributed to an ensemble evaluation.
        assert "training_history.csv" not in hybrid["artifacts"]
        report, accuracy = read_report(client.artifact(hybrid["id"], "final_val_classification_report.json"))
        matrix = read_confusion(client.artifact(hybrid["id"], "final_val_confusion_matrix.csv"))
        assert accuracy == pytest.approx(np.trace(matrix) / matrix.to_numpy().sum())
        assert len(report) >= 3
        response = transport.get("/api/v1/experiments/artifact", params={"run_id": "../../|final_val", "name": "../../.env"})
        assert response.status_code == 404


def test_report_evidence_is_bound_to_the_active_checkpoint_pair(tmp_path, monkeypatch):
    from hashlib import sha256
    import json
    from types import SimpleNamespace
    from app.reports import project_evidence
    monkeypatch.setattr(settings, 'REPORTS_DIR', str(tmp_path))
    ensemble, dl = tmp_path / 'model.joblib', tmp_path / 'model.pth'
    ensemble.write_bytes(b'ensemble')
    dl.write_bytes(b'deep-learning')
    directory = tmp_path / 'verified_project'
    directory.mkdir()
    (directory / 'project_overview.json').write_text(json.dumps({
        'schema_version': 1, 'artifacts': [{'kind': kind, 'sha256': sha256(path.read_bytes()).hexdigest()}
        for kind, path in [('ensemble', ensemble), ('dl', dl)]]}), encoding='utf-8')
    engine = SimpleNamespace(checkpoint_path=ensemble, dl=SimpleNamespace(checkpoint_path=dl))
    assert project_evidence(engine)['matches_active_checkpoint'] is True
    dl.write_bytes(b'a different checkpoint')
    assert project_evidence(engine)['matches_active_checkpoint'] is False
    assert project_evidence(SimpleNamespace(checkpoint_path=ensemble, dl=None))['matches_active_checkpoint'] is False


def test_checkpoint_architecture_and_class_metadata_are_respected(tmp_path):
    import torch
    model = build_rgb_model("resnet18_rgb")
    path = tmp_path / "rgb.pth"
    mapping = {"Rust": 0, "Health": 1, "Other": 2}
    torch.save({"model_state_dict": model.state_dict(),
                "serving": {"model_name": "resnet18_rgb", "class_to_idx": mapping, "image_size": 32}}, path)
    predictor = TorchPredictor(path, "incorrect_default")
    assert predictor.classes == ["Rust", "Health", "Other"]
    assert predictor.predict_proba(np.zeros((64, 64, 3), dtype=np.uint8)).shape == (3,)
    assert postprocess_output([.8, .1, .1], is_probabilities=True, class_names=predictor.classes).prediction == "Rust"
    torch.save({"model_state_dict": {"wrong": torch.zeros(1)}}, path)
    with pytest.raises(RuntimeError):
        TorchPredictor(path, "resnet18")


def test_channel_layout_preserves_chw_instead_of_slicing_spatial_width():
    ms = np.arange(5 * 64 * 64).reshape(5, 64, 64)
    assert np.array_equal(as_chw(ms, 5), ms)
    assert np.array_equal(as_chw(ms.transpose(1, 2, 0), 5), ms)
    hs = np.arange(125 * 32 * 32).reshape(125, 32, 32)
    features, valid = chemometric_features(hs, ms, np.zeros((64, 64, 3)))
    assert features.shape == (916,) and valid
    assert np.isfinite(features).all()


def test_serving_features_match_frozen_v6_training_extractor():
    fixture = json.loads((Path(__file__).parent / "fixtures/v6_features.json").read_text())
    rng = np.random.default_rng(fixture["seed"])
    hs = rng.uniform(0, 4096, (125, 32, 32)).astype(np.float32)
    ms = rng.uniform(0, 4096, (5, 64, 64)).astype(np.float32)
    rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    features, valid = chemometric_features(hs, ms, rgb.astype(np.float32) / 255)
    np.testing.assert_allclose(features, fixture["features"], rtol=1e-6, atol=1e-7)
    assert valid == fixture["valid_hs"]


def test_126_band_source_hs_keeps_the_training_bands_in_ui_and_api():
    from app.uploads import decode_spectral as api_decode
    raw = np.arange(32 * 32 * 126, dtype=np.uint16).reshape(32, 32, 126)
    expected = raw[..., :125].transpose(2, 0, 1)
    for array in (raw, raw.transpose(2, 0, 1)):
        stream = BytesIO()
        np.save(stream, array)
        ui_array = decode_spectral(InputFile("leaf.npy", "HS", stream.getvalue())).array
        api_array = api_decode(stream.getvalue(), "leaf.npy", 125)
        np.testing.assert_array_equal(ui_array, expected)
        np.testing.assert_array_equal(api_array, expected)
        np.testing.assert_array_equal(as_chw(array, 125), expected)


def test_full_hybrid_loads_sscfnet_and_uses_dl_for_zero_hs(tmp_path):
    """Synthetic DL weights verify architecture/TTA/blending, not trained accuracy."""
    import torch
    from src.models.model import SSCFNetClassifier
    dl_model = SSCFNetClassifier(rgb_pretrained=False)
    path = tmp_path / "sscfnet.pth"
    torch.save({"model_state_dict": dl_model.state_dict(), "is_multimodal": True,
                "serving": {"model_name": "resnet18", "class_to_idx": {"Health": 0, "Other": 1, "Rust": 2}}}, path)
    engine = HybridPredictor(MODEL_ROOT / "checkpoints/hybrid_ensemble_v6.joblib", MODEL_ROOT, dl_path=path)
    assert engine.dl is not None and not engine.warnings
    assert engine.name.startswith("Hybrid Ensemble v6")
    request = bundle()
    hs, ms, rgb = preprocess_uav_hs(request.files[0].array)
    features, _ = chemometric_features(hs, ms, rgb.astype(np.float32) / 255)
    expected = (.3 * engine.dl.predict_proba(rgb, ms, hs)
                + .5 * engine.svm.predict_proba(features[None])[0]
                + .2 * engine.lr.predict_proba(features[None])[0])
    np.testing.assert_allclose(engine.predict_proba(rgb, ms, hs), expected, atol=1e-6)
    zero_hs = np.zeros_like(hs)
    np.testing.assert_allclose(engine.predict_proba(rgb, ms, zero_hs),
                               engine.dl.predict_proba(rgb, ms, zero_hs), atol=1e-6)


def test_optional_rgb_checkpoint_enables_both_modes(tmp_path, monkeypatch):
    import torch
    real_settings(monkeypatch)
    path = tmp_path / "rgb.pth"
    model = build_rgb_model("resnet18_rgb")
    torch.save({"model_state_dict": model.state_dict()}, path)
    monkeypatch.setattr(settings, "RGB_MODEL_PATH", str(path))
    rgb_buf = BytesIO()
    Image.new("RGB", (64, 64), (64, 160, 90)).save(rgb_buf, "PNG")
    rgb_only = validate_bundle("rgb", [decode_rgb(InputFile("leaf.png", "RGB", rgb_buf.getvalue()))])
    with TestClient(app) as transport:
        api = ApiClient("http://testserver/api/v1", transport)
        assert api.status()["health"]["supported_modes"] == ["rgb", "multimodal"]
        with pytest.raises(ApiError, match="HS"):
            api.predict(rgb_only)
        result = ApiAnalysisService(api).analyze(bundle())
        assert not result.mock_mode and result.mode == "multimodal"
