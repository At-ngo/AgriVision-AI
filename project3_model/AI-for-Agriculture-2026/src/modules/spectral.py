"""Shared numerical preprocessing for training and API inference (CHW arrays)."""

import numpy as np
from PIL import Image


CLASS_NAMES = ("Health", "Other", "Rust")

# Exact 0-indexed HS band indices matching the dataset's 5 MS bands:
# Blue (~482nm), Green (~550nm), Red (~650nm), Red Edge (~738nm), NIR (~834nm)
MS_BAND_INDICES = (8, 25, 50, 72, 96)
RGB_FROM_MS_INDICES = (2, 1, 0)  # Red, Green, Blue


def _resize_chw_pil(arr_chw: np.ndarray, out_hw: tuple[int, int], resample) -> np.ndarray:
    out_h, out_w = out_hw
    c, h, w = arr_chw.shape
    if (h, w) == (out_h, out_w):
        return arr_chw.astype(np.float32, copy=True)
    out = np.empty((c, out_h, out_w), dtype=np.float32)
    for i in range(c):
        im = Image.fromarray(arr_chw[i].astype(np.float32, copy=False), mode="F")
        out[i] = np.asarray(im.resize((out_w, out_h), resample=resample), dtype=np.float32)
    return out


def _resize_bilinear_no_aa(arr_chw: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    c, h, w = arr_chw.shape
    out_h, out_w = out_hw
    if (h, w) == (out_h, out_w):
        return arr_chw.astype(np.float32, copy=True)
    gy = np.clip((np.arange(out_h, dtype=np.float32) + 0.5) * (h / out_h) - 0.5, 0.0, h - 1.0)
    gx = np.clip((np.arange(out_w, dtype=np.float32) + 0.5) * (w / out_w) - 0.5, 0.0, w - 1.0)
    y0 = np.floor(gy).astype(np.int32)
    x0 = np.floor(gx).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (gy - y0)[None, :, None]
    wx = (gx - x0)[None, None, :]
    ia = arr_chw[:, y0[:, None], x0[None, :]]
    ib = arr_chw[:, y0[:, None], x1[None, :]]
    ic = arr_chw[:, y1[:, None], x0[None, :]]
    id_ = arr_chw[:, y1[:, None], x1[None, :]]
    return (
        ia * (1.0 - wy) * (1.0 - wx)
        + ib * (1.0 - wy) * wx
        + ic * wy * (1.0 - wx)
        + id_ * wy * wx
    ).astype(np.float32)


def ms_to_rgb_percentile(ms_chw: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    """Generate true-color RGB (H, W, 3) uint8 from MS (5, H, W) via per-channel 2-98% stretch."""
    ms_chw = as_chw(ms_chw, 5)
    _, h, w = ms_chw.shape
    if np.all(ms_chw == 0):
        return np.zeros((h, w, 3), dtype=np.uint8)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for out_c, ms_c in enumerate(RGB_FROM_MS_INDICES):
        plane = ms_chw[ms_c].astype(np.float32)
        lo, hi = np.percentile(plane, [p_lo, p_hi])
        if hi > lo:
            stretched = np.clip((plane - lo) / (hi - lo), 0.0, 1.0)
            rgb[:, :, out_c] = (stretched * 255.0).astype(np.uint8)
    return rgb


def uav_hs_pipeline_route(h: int, w: int) -> str:
    """Identify the spatial preprocessing route applied to an incoming UAV HS cube."""
    if (h, w) == (64, 64):
        return "64x64_direct_ms_rgb_compress_hs32"
    if (h, w) == (32, 32):
        return "32x32_upscale_ms_rgb_keep_hs32"
    if h >= 64 and w >= 64:
        return "highres_downsample_ms64_and_hs32"
    return "lowres_upscale_ms64_and_resample_hs32"


def preprocess_uav_hs(
    hs_raw: np.ndarray,
    target_ms_hw: tuple[int, int] = (64, 64),
    target_hs_hw: tuple[int, int] = (32, 32),
    ibp_iters: int = 6,
    hf_gain: float = 0.88,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a single UAV HS cube into aligned (hs_32, ms_64, rgb_64) model inputs.

    - If HS is 64x64 (or >= 64x64): extracts MS (5, 64, 64) and RGB (64, 64, 3) directly
      before compressing HS down to 32x32 via antialiased bilinear resampling.
    - If HS is 32x32 (or < 64x64): upscales the 5 target bands to 64x64 using Iterative
      Back-Projection (IBP) + Nullspace High-Frequency Restoration to generate MS and RGB,
      while preserving 32x32 HS for the model.
    """
    hs_chw = as_chw(hs_raw, 125)
    _, h, w = hs_chw.shape
    if min(h, w) < 2:
        raise ValueError("Spatial dimensions of HS must be at least 2x2")

    orig_dtype = hs_chw.dtype
    is_u16 = orig_dtype == np.uint16
    out_spec_dtype = np.uint16 if is_u16 else np.float32
    th, tw = target_ms_hw

    if np.all(hs_chw == 0):
        return (
            np.zeros((125, *target_hs_hw), dtype=out_spec_dtype),
            np.zeros((5, th, tw), dtype=out_spec_dtype),
            np.zeros((th, tw, 3), dtype=np.uint8),
        )

    hs_f32 = hs_chw.astype(np.float32)
    clip_min = 0.0 if hs_f32.min() >= 0.0 else -np.inf
    clip_max = 65535.0 if is_u16 else np.inf
    ms_src = hs_f32[list(MS_BAND_INDICES)]  # (5, H, W)

    if (h, w) == (th, tw):
        ms_64_f = ms_src
    elif h >= th and w >= tw:
        ms_64_f = np.clip(_resize_chw_pil(ms_src, (th, tw), Image.Resampling.BILINEAR), clip_min, clip_max)
    else:
        x = np.clip(_resize_chw_pil(ms_src, (th, tw), Image.Resampling.BICUBIC), clip_min, clip_max)
        for _ in range(ibp_iters):
            pred_low = _resize_chw_pil(x, (h, w), Image.Resampling.BILINEAR)
            err_up = _resize_chw_pil(ms_src - pred_low, (th, tw), Image.Resampling.BICUBIC)
            x = np.clip(x + err_up, clip_min, clip_max)
        if hf_gain > 0.0:
            smooth = _resize_bilinear_no_aa(_resize_chw_pil(x, (h, w), Image.Resampling.BILINEAR), (th, tw))
            detail = x - smooth
            d_err = _resize_chw_pil(detail, (h, w), Image.Resampling.BILINEAR)
            detail_null = detail - _resize_chw_pil(d_err, (th, tw), Image.Resampling.BICUBIC)
            x = np.clip(x + hf_gain * detail_null, clip_min, clip_max)
        ms_64_f = x

    if (h, w) == target_hs_hw:
        hs_32 = hs_chw if is_u16 else hs_f32
    else:
        hs_low = np.clip(_resize_chw_pil(hs_f32, target_hs_hw, Image.Resampling.BILINEAR), clip_min, clip_max)
        hs_32 = np.round(hs_low).astype(np.uint16) if is_u16 else hs_low.astype(np.float32)

    ms_64 = np.round(ms_64_f).astype(np.uint16) if is_u16 else ms_64_f.astype(np.float32)
    rgb_64 = ms_to_rgb_percentile(ms_64, p_lo=2.0, p_hi=98.0)
    return hs_32, ms_64, rgb_64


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
