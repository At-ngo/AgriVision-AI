"""Bounded image decoding and canonical channel-first spectral inputs."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import tifffile

from core.config import MAX_ARRAY_BYTES, MAX_FILE_BYTES, MAX_RGB_BYTES, MAX_RGB_PIXELS


class InputError(ValueError):
    """A recoverable input problem to show beside the corresponding uploader."""


@dataclass(frozen=True)
class InputFile:
    name: str
    modality: str
    data: bytes


@dataclass
class DecodedFile:
    source: InputFile
    array: np.ndarray

    @property
    def metadata(self):
        a = self.array
        channels, height, width = (3, a.shape[0], a.shape[1]) if self.source.modality == "RGB" else a.shape
        return {
            "name": self.source.name, "modality": self.source.modality,
            "bytes": len(self.source.data), "width": width, "height": height,
            "channels": channels, "dtype": str(a.dtype),
        }


@dataclass
class AnalysisInput:
    mode: str
    files: list[DecodedFile]
    origin: str
    rgb_array: np.ndarray | None = None
    ms_array: np.ndarray | None = None
    hs_model_array: np.ndarray | None = None
    pipeline_route: str = ""

    @property
    def fingerprint(self):
        digest = sha256(self.mode.encode())
        for file in self.files:
            digest.update(file.source.modality.encode())
            digest.update(file.source.name.encode())
            digest.update(file.source.data)
        return digest.hexdigest()


def check_size(data: bytes, limit=MAX_FILE_BYTES):
    if not data:
        raise InputError("Tệp rỗng. Hãy chọn lại tệp có dữ liệu.")
    if len(data) > limit:
        raise InputError(f"Tệp vượt giới hạn {limit // 1024 // 1024} MB.")


def _check_shape(shape, dtype):
    if len(shape) != 3 or any(int(n) <= 0 for n in shape):
        raise InputError("Dữ liệu phổ phải là mảng 3 chiều với kích thước dương (C, H, W) hoặc (H, W, C).")
    dtype = np.dtype(dtype)
    if dtype.kind not in "uif":
        raise InputError("Dữ liệu phổ phải chứa số thực hoặc số nguyên, không nhận object/chuỗi/số phức.")
    size = 1
    for dimension in shape:
        size *= int(dimension)
    if size * dtype.itemsize > MAX_ARRAY_BYTES:
        raise InputError("Dữ liệu sau giải nén vượt giới hạn 128 MB. Hãy dùng một vùng ảnh nhỏ hơn.")


def decode_rgb(source: InputFile):
    check_size(source.data, MAX_RGB_BYTES)
    if Path(source.name).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise InputError("Ảnh RGB cần có định dạng PNG, JPG hoặc JPEG.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(source.data)) as image:
                if image.format not in {"PNG", "JPEG"}:
                    raise InputError("Nội dung tệp không phải ảnh PNG/JPEG.")
                if image.width * image.height > MAX_RGB_PIXELS:
                    raise InputError("Ảnh RGB vượt 24 triệu điểm ảnh. Hãy giảm kích thước trước khi tải.")
                array = np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()
    except InputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InputError("Không đọc được ảnh RGB. Tệp có thể hỏng hoặc quá lớn.") from exc
    return DecodedFile(source, array)


def decode_spectral(source: InputFile):
    check_size(source.data)
    channels = {"MS": 5, "HS": 125}.get(source.modality)
    if channels is None:
        raise InputError("Chỉ hỗ trợ dữ liệu phổ MS và HS.")
    try:
        suffix = Path(source.name).suffix.lower()
        stream = BytesIO(source.data)
        if suffix == ".npy":
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise InputError("Chỉ hỗ trợ NPY phiên bản 1 và 2. Hãy lưu lại mảng số bằng np.save.")
            _check_shape(shape, dtype)
            stream.seek(0)
            array = np.load(stream, allow_pickle=False)
        elif suffix in {".tif", ".tiff"}:
            with tifffile.TiffFile(stream) as image:
                series = image.series[0]
                _check_shape(series.shape, series.dtype)
                array = series.asarray()
        else:
            raise InputError("MS/HS cần có định dạng NPY, TIF hoặc TIFF.")
        _check_shape(array.shape, array.dtype)
        if array.shape[0] == channels:
            pass
        elif array.shape[-1] == channels:
            array = array.transpose(2, 0, 1)
        elif channels == 125 and array.shape[0] == 126:
            array = array[:125]
        elif channels == 125 and array.shape[-1] == 126:
            array = array[..., :125].transpose(2, 0, 1)
        else:
            raise InputError(f"{source.modality} cần {channels} kênh; mảng nhận được có kích thước {array.shape}.")
        if not np.isfinite(array).all():
            raise InputError("Dữ liệu chứa NaN hoặc vô cực. Hãy kiểm tra lại tệp.")
        if min(array.shape[1:]) < 2:
            raise InputError("Mỗi chiều không gian MS/HS cần ít nhất 2 pixel.")
        return DecodedFile(source, np.ascontiguousarray(array))
    except InputError:
        raise
    except (ValueError, OSError, EOFError, IndexError, KeyError, TypeError, NotImplementedError, tifffile.TiffFileError, struct.error) as exc:
        raise InputError("Không đọc được dữ liệu phổ. Hãy kiểm tra định dạng và cấu trúc tệp.") from exc


MS_BAND_INDICES = (8, 25, 50, 72, 96)
RGB_FROM_MS_INDICES = (2, 1, 0)
MS_BAND_NAMES = (
    "Blue (~480nm)",
    "Green (~550nm)",
    "Red (~650nm)",
    "Red Edge (740nm)",
    "NIR (833nm)",
)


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


def uav_hs_pipeline_route(h: int, w: int) -> str:
    if (h, w) == (64, 64):
        return "64x64_direct_ms_rgb_compress_hs32"
    if (h, w) == (32, 32):
        return "32x32_upscale_ms_rgb_keep_hs32"
    if h >= 64 and w >= 64:
        return "highres_downsample_ms64_and_hs32"
    return "lowres_upscale_ms64_and_resample_hs32"


def preprocess_uav_hs(
    hs_chw: np.ndarray,
    target_ms_hw: tuple[int, int] = (64, 64),
    target_hs_hw: tuple[int, int] = (32, 32),
    ibp_iters: int = 6,
    hf_gain: float = 0.88,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize (hs_32, ms_64, rgb_64) from a decoded CHW 125-band UAV HS cube."""
    _, h, w = hs_chw.shape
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
    ms_src = hs_f32[list(MS_BAND_INDICES)]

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
    rgb_64 = np.zeros((th, tw, 3), dtype=np.uint8)
    for out_c, ms_c in enumerate(RGB_FROM_MS_INDICES):
        plane = ms_64[ms_c].astype(np.float32)
        lo, hi = np.percentile(plane, [2.0, 98.0])
        if hi > lo:
            rgb_64[:, :, out_c] = (np.clip((plane - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
    return hs_32, ms_64, rgb_64


def validate_bundle(mode: str, files: list[DecodedFile], origin="upload"):
    expected = ["RGB"] if mode == "rgb" else ["HS"]
    if mode not in {"rgb", "multimodal"}:
        raise InputError("Chế độ phân tích không hợp lệ.")
    if [f.source.modality for f in files] != expected:
        if mode == "multimodal":
            raise InputError("Cần 1 tệp siêu phổ HS (125 kênh) từ cảm biến UAV.")
        raise InputError("Cần 1 tệp ảnh RGB.")
    if mode == "rgb":
        return AnalysisInput(mode, files, origin, rgb_array=files[0].array)
    hs_arr = files[0].array
    _, h, w = hs_arr.shape
    hs_32, ms_64, rgb_64 = preprocess_uav_hs(hs_arr)
    return AnalysisInput(
        mode=mode,
        files=files,
        origin=origin,
        rgb_array=rgb_64,
        ms_array=ms_64,
        hs_model_array=hs_32,
        pipeline_route=uav_hs_pipeline_route(h, w),
    )


def band_preview(array, band):
    """Per-band 2–98 percentile stretch for display only; never inference input."""
    plane = array[band].astype(np.float64)
    lo, hi = np.percentile(plane, (2, 98))
    if hi <= lo:
        return np.zeros(plane.shape, dtype=np.uint8)
    return (np.clip((plane - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
