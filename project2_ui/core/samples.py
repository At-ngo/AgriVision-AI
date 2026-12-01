"""External leaf photographs and synthetic spectral arrays for UI demonstrations."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from core.data import InputFile, decode_rgb, decode_spectral, validate_bundle

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@lru_cache(maxsize=3)
def sample_files(key="health"):
    rng = np.random.default_rng({"health": 21, "rust": 32, "other": 43}[key])
    name = f"demo_{key}"
    photo = ASSETS / "samples" / (key + ".jpg")
    files = [InputFile(name + ".jpg", "RGB", photo.read_bytes())]
    for modality, channels, size in (("MS", 5, 64), ("HS", 125, 32)):
        y, x = np.mgrid[:size, :size] / size
        spatial = np.exp(-((x - .5)**2 + (y - .5)**2) * 8)
        response = np.linspace(.3, .9, channels)[:, None, None]
        array = (spatial * response + rng.normal(0, .015, (channels, size, size))).astype("float32")
        buffer = BytesIO()
        np.save(buffer, array, allow_pickle=False)
        files.append(InputFile(name + ".npy", modality, buffer.getvalue()))
    return tuple(files)


def sample_bundle(key, mode):
    files = sample_files(key)
    decoded = [decode_rgb(files[0])]
    if mode == "multimodal":
        decoded.extend(decode_spectral(f) for f in files[1:])
    return validate_bundle(mode, decoded, origin=f"sample:{key}")


def sample_zip(key):
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for file in sample_files(key):
            archive.writestr(f"{file.modality}/{file.name}", file.data)
        archive.writestr("README.txt",
            "UI DEMONSTRATION ONLY. RGB: external PlantVillage photograph, not this project's training dataset. "
            "MS/HS: synthetic arrays, not paired sensor measurements. Results are simulated.\n"
            "Photo attribution: PlantVillage, Mohanty, Hughes & Salathe, CC BY-SA 3.0. Original photo unchanged.\n"
            "Source and license: https://huggingface.co/datasets/mohanty/PlantVillage\n")
        manifest = ASSETS / "sources.json"
        if manifest.exists():
            archive.writestr("sources.json", manifest.read_bytes())
    return buffer.getvalue()
