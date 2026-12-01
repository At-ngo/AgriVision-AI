"""Expose named training artifacts from a configured outputs directory."""

from pathlib import Path
from functools import lru_cache
import hashlib
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from app.config import settings
from app.model_loader import get_model_manager

router = APIRouter(tags=["Experiments"])
LIMIT = 5 * 1024 * 1024
KINDS = {"report": ("classification_report.json", "final_val_classification_report.json"),
         "confusion": ("confusion_matrix.csv", "final_val_confusion_matrix.csv")}


def read_metadata(path, root):
    if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
        return {}
    try:
        with path.open('rb') as handle:
            data = handle.read(LIMIT + 1)
        value = json.loads(data) if len(data) <= LIMIT else None
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=8)
def file_hash(path, modified, size):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def project_evidence(engine):
    root = Path(settings.REPORTS_DIR).resolve()
    overview = read_metadata(root / 'verified_project/project_overview.json', root)
    if overview.get('schema_version') != 1:
        return None
    expected = {item.get('kind'): item.get('sha256') for item in overview.get('artifacts', [])}
    matches = []
    for kind, predictor in (('ensemble', engine), ('dl', getattr(engine, 'dl', None))):
        path = getattr(predictor, 'checkpoint_path', None)
        if path is None or not Path(path).is_file():
            matches.append(False)
            continue
        try:
            stat = Path(path).stat()
            matches.append(file_hash(str(path), stat.st_mtime_ns, stat.st_size) == expected.get(kind))
        except OSError:
            matches.append(False)
    overview['matches_active_checkpoint'] = all(matches)
    return overview


def catalog():
    root = Path(settings.REPORTS_DIR).resolve()
    if not root.is_dir():
        return []
    groups = {}
    for index, path in enumerate(sorted(root.rglob("*"))):
        if index > 5000:
            break
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            continue
        directory = path.parent.relative_to(root).as_posix()
        if path.name in ("training_history.csv", "validation_predictions.csv"):
            prefix, canonical = "final_val", path.name
        else:
            match = next(((suffix, canonical) for suffix, canonical in KINDS.values()
                          if path.name.endswith("_" + suffix)), None)
            if match is None:
                continue
            suffix, canonical = match
            prefix = path.name[:-(len(suffix) + 1)]
        run_id = f"{directory}|{prefix}"
        run = groups.setdefault(run_id, dict(id=run_id, label=f"{directory} · {prefix}", artifacts={}))
        run["artifacts"][canonical] = path.relative_to(root).as_posix()
        metadata = read_metadata(path.parent / 'run_metadata.json', root)
        if metadata:
            run['label'] = str(metadata.get('label', run['label']))
            run['metadata'] = {key: metadata[key] for key in ('scope', 'samples', 'accuracy', 'macro_f1', 'checkpoint_sha256', 'manifest_sha256') if key in metadata}
    return list(groups.values())


@router.get("/experiments")
def experiments():
    manager = get_model_manager()
    engine = manager.engines.get("multimodal")
    return {"runs": catalog(),
            "checkpoint_metrics": getattr(engine, "metrics", {}),
            "runtime": {**manager.get_status_info(), 'weights': getattr(engine, 'weights', {}),
                        'components': {'dl': getattr(engine, 'dl', None) is not None,
                                       'svm': hasattr(engine, 'svm'), 'lr': hasattr(engine, 'lr')}},
            "project": project_evidence(engine),
            "metrics_scope": "Hybrid Ensemble v6 đầy đủ trên tập validation; không phải độ chính xác của chế độ Spectral Ensemble riêng."}


@router.get("/experiments/artifact")
def artifact(run_id: str, name: str):
    run = next((run for run in catalog() if run["id"] == run_id), None)
    if run is None or name not in run["artifacts"]:
        raise HTTPException(404, "Không tìm thấy tệp thực nghiệm.")
    root = Path(settings.REPORTS_DIR).resolve()
    path = (root / run["artifacts"][name]).resolve()
    if not path.is_relative_to(root):
        raise HTTPException(404, "Không tìm thấy tệp thực nghiệm.")
    with path.open("rb") as handle:
        data = handle.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise HTTPException(413, "Tệp báo cáo vượt 5 MB.")
    return Response(data, media_type="application/json" if name.endswith(".json") else "text/csv")
