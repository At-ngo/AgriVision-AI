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


def validate_bundle(mode: str, files: list[DecodedFile], origin="upload"):
    expected = ["RGB"] if mode == "rgb" else ["RGB", "MS", "HS"]
    if mode not in {"rgb", "multimodal"}:
        raise InputError("Chế độ phân tích không hợp lệ.")
    if [f.source.modality for f in files] != expected:
        raise InputError("Cần đủ dữ liệu RGB, MS và HS cho cùng một mẫu.")
    if mode == "multimodal":
        names = {Path(f.source.name).stem.casefold() for f in files}
        if len(names) != 1:
            raise InputError("Ba tệp cần cùng tên gốc (ví dụ sample.png, sample.npy, sample.tif) để ghép đúng mẫu.")
    return AnalysisInput(mode, files, origin)


def band_preview(array, band):
    """Per-band 2–98 percentile stretch for display only; never inference input."""
    plane = array[band].astype(np.float64)
    lo, hi = np.percentile(plane, (2, 98))
    if hi <= lo:
        return np.zeros(plane.shape, dtype=np.uint8)
    return (np.clip((plane - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
