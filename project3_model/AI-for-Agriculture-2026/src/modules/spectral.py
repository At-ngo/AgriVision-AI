"""Shared numerical preprocessing for training and API inference (CHW arrays)."""

import numpy as np


CLASS_NAMES = ("Health", "Other", "Rust")


def as_chw(data, channels):
    array = np.asarray(data)
    if array.ndim != 3 or min(array.shape) <= 0:
        raise ValueError("Spectral input must be a non-empty 3D array")
    if array.shape[0] == channels:
        pass
    elif array.shape[-1] == channels:
        array = array.transpose(2, 0, 1)
    elif channels == 125 and array.shape[0] == 126:
        # 159 source HS TIFFs contain an extra band. Training retained bands 0..124.
        array = array[:125]
    elif channels == 125 and array.shape[-1] == 126:
        array = array[..., :125].transpose(2, 0, 1)
    else:
        raise ValueError(f"Expected exactly {channels} channels, received {array.shape}")
    if array.dtype.kind not in "uif" or not np.isfinite(array).all():
        raise ValueError("Spectral input must contain finite real numbers")
    return np.ascontiguousarray(array)


def normalize_spectral(data):
    """The dataset's global min/max transform; raw arrays remain available for ML."""
    data = np.asarray(data, dtype=np.float32)
    low, high = float(data.min()), float(data.max())
    if high > low:
        data = (data - low) / (high - low)
    elif high > 1.0:
        data = data / 65535.0
    return data


def chemometric_features(hs, ms, rgb):
    """Exactly the 916 features used to fit hybrid_ensemble_v6.joblib.

    Spectra are raw sensor values, RGB is HWC float32 in [0, 1]. No preview
    contrast stretching or DL min/max normalization is applied here.
    """
    hs = as_chw(hs, 125).astype(np.float32)
    ms = as_chw(ms, 5).astype(np.float32)
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or min(*hs.shape[1:], *ms.shape[1:]) < 2:
        raise ValueError("Invalid spatial dimensions")
    norm = np.linalg.norm(hs, axis=0, keepdims=True) + 1e-6
    h_norm = hs / norm
    mask = norm[0] > np.percentile(norm[0], 25)
    if mask.sum() < 5:
        mask = np.ones(hs.shape[1:], dtype=bool)
    h_fg = h_norm[:, mask]
    mean_spec, std_spec = h_fg.mean(axis=1), h_fg.std(axis=1)
    smooth_spec = np.convolve(mean_spec, np.ones(5, dtype=np.float32) / 5.0, mode="valid")
    sub25 = mean_spec.reshape(25, 5).mean(axis=1)
    sub25_std = h_fg.reshape(25, 5, -1).mean(axis=1).std(axis=1)
    ratios = [(sub25[j] - sub25[i]) / (sub25[j] + sub25[i] + 1e-6)
              for i in range(25) for j in range(i + 1, 25)]
    m_norm = ms / (np.linalg.norm(ms, axis=0, keepdims=True) + 1e-6)
    q_ms = np.percentile(m_norm, [10, 25, 50, 75, 90], axis=(1, 2)).flatten()
    dx_ms = np.abs(np.diff(ms, axis=2)).mean(axis=(1, 2)) / (ms.mean(axis=(1, 2)) + 1e-6)
    dy_ms = np.abs(np.diff(ms, axis=1)).mean(axis=(1, 2)) / (ms.mean(axis=(1, 2)) + 1e-6)
    ndvi = (ms[4] - ms[2]) / (ms[4] + ms[2] + 1e-5)
    ndre = (ms[4] - ms[3]) / (ms[4] + ms[3] + 1e-5)
    gndvi = (ms[4] - ms[1]) / (ms[4] + ms[1] + 1e-5)
    q_vi = np.concatenate([np.percentile(v, [10, 25, 50, 75, 90]) for v in (ndvi, ndre, gndvi)])
    q_rgb = np.percentile(rgb.reshape(-1, 3), [10, 25, 50, 75, 90], axis=0).flatten()
    r_g = (rgb[:, :, 0] - rgb[:, :, 1]) / (rgb[:, :, 0] + rgb[:, :, 1] + 1e-6)
    g_b = (rgb[:, :, 1] - rgb[:, :, 2]) / (rgb[:, :, 1] + rgb[:, :, 2] + 1e-6)
    vector = np.concatenate([
        mean_spec, std_spec, np.diff(smooth_spec), np.diff(smooth_spec, n=2),
        sub25, sub25_std, np.asarray(ratios, dtype=np.float32), q_ms, dx_ms, dy_ms,
        q_vi, q_rgb, np.percentile(r_g, [10, 25, 50, 75, 90, 95]),
        np.percentile(g_b, [10, 25, 50, 75, 90, 95]),
    ])
    return np.nan_to_num(vector.astype(np.float32)), bool(hs.max() > 0)
