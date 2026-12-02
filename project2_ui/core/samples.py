"""External leaf photographs and synthetic UAV HS cubes for UI demonstrations."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from core.data import InputFile, decode_rgb, decode_spectral, validate_bundle

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@lru_cache(maxsize=3)
def sample_files(key="health"):
    rng = np.random.default_rng({"health": 21, "rust": 32, "other": 43}[key])
    name = f"demo_{key}"
    photo_path = ASSETS / "samples" / (key + ".jpg")
    with Image.open(photo_path) as im:
        rgb_64 = np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    # Construct a synthetic 64x64x125 uint16 UAV HS cube (450-950nm) whose visible bands
    # reflect the leaf photograph and NIR bands exhibit a realistic vegetation red-edge.
    wl = np.linspace(450.0, 950.0, 125, dtype=np.float32)[:, None, None]
    w_b = np.exp(-0.5 * ((wl - 480.0) / 28.0) ** 2)
    w_g = np.exp(-0.5 * ((wl - 550.0) / 35.0) ** 2)
    w_r = np.exp(-0.5 * ((wl - 650.0) / 40.0) ** 2)
    w_vis = w_b + w_g + w_r + 1e-6
    vis = (w_b * rgb_64[:, :, 2] + w_g * rgb_64[:, :, 1] + w_r * rgb_64[:, :, 0]) / w_vis
    red_edge = 1.0 / (1.0 + np.exp(-(wl - 715.0) / 14.0))
    nir_level = {"health": 0.78, "rust": 0.52, "other": 0.62}[key]
    veg_vigor = (0.4 + 0.6 * rgb_64[:, :, 1])[None, :, :]
    cube = ((1.0 - red_edge) * (0.12 + 0.45 * vis) + red_edge * nir_level * veg_vigor) * 4500.0
    cube = np.clip(cube + rng.normal(0.0, 12.0, cube.shape), 80.0, 5000.0).astype(np.uint16)

    buffer = BytesIO()
    np.save(buffer, cube, allow_pickle=False)
    return (
        InputFile(name + ".npy", "HS", buffer.getvalue()),
        InputFile(name + ".jpg", "RGB", photo_path.read_bytes()),
    )


def sample_bundle(key, mode):
    hs_file, rgb_file = sample_files(key)
    if mode == "rgb":
        return validate_bundle("rgb", [decode_rgb(rgb_file)], origin=f"sample:{key}")
    return validate_bundle("multimodal", [decode_spectral(hs_file)], origin=f"sample:{key}")


def sample_zip(key):
    buffer = BytesIO()
    hs_file, _ = sample_files(key)
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr(f"HS/{hs_file.name}", hs_file.data)
        archive.writestr("README.txt",
            "UI DEMONSTRATION ONLY. Synthetic 125-band UAV HS cube modulated from a PlantVillage leaf photo. "
            "Not paired field sensor measurements; results in mock mode are simulated.\n"
            "Photo attribution: PlantVillage, Mohanty, Hughes & Salathe, CC BY-SA 3.0.\n"
            "Source and license: https://huggingface.co/datasets/mohanty/PlantVillage\n")
        manifest = ASSETS / "sources.json"
        if manifest.exists():
            archive.writestr("sources.json", manifest.read_bytes())
    return buffer.getvalue()
