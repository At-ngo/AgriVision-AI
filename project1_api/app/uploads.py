"""Bounded multipart decoding before dispatching to the model."""

from io import BytesIO
from pathlib import Path
import warnings

import numpy as np
from PIL import Image, ImageOps
import tifffile

from app import model_bridge
from app.config import settings
from app.predict import ImageValidationError, validate_image
from src.modules.spectral import as_chw


async def read_upload(upload, limit_mb):
    data = await upload.read(limit_mb * 1024 * 1024 + 1)
    if len(data) > limit_mb * 1024 * 1024:
        raise ImageValidationError(f"Tệp vượt giới hạn {limit_mb} MB.", "PAYLOAD_TOO_LARGE")
    if not data:
        raise ImageValidationError("Tệp tải lên rỗng.", "EMPTY_FILE")
    return data


def decode_rgb(data, filename):
    if Path(filename).suffix.lower() not in settings.ALLOWED_IMAGE_EXTENSIONS:
        raise ImageValidationError("Chỉ chấp nhận định dạng ảnh JPG, JPEG hoặc PNG.")
    validate_image(data)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.width * image.height > settings.MAX_RGB_PIXELS:
                    raise ValueError("Ảnh RGB vượt 24 triệu pixel.")
                return np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()
    except (OSError, ValueError, Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise ImageValidationError(str(exc), "CORRUPTED_IMAGE") from exc


def _check_shape(shape, dtype):
    if len(shape) != 3 or any(n <= 0 for n in shape) or np.dtype(dtype).kind not in "uif":
        raise ValueError("MS/HS cần mảng số thực 3 chiều.")
    size = int(np.prod(shape, dtype=object)) * np.dtype(dtype).itemsize
    if size > settings.MAX_ARRAY_BYTES:
        raise ValueError("Mảng phổ sau giải mã vượt 128 MB.")


def decode_spectral(data, filename, channels):
    try:
        stream = BytesIO(data)
        suffix = Path(filename).suffix.lower()
        if suffix == ".npy":
            version = np.lib.format.read_magic(stream)
            readers = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}
            if version not in readers:
                raise ValueError("Chỉ hỗ trợ NPY phiên bản 1/2.")
            shape, _, dtype = readers[version](stream)
            _check_shape(shape, dtype)
            stream.seek(0)
            array = np.load(stream, allow_pickle=False)
        elif suffix in {".tif", ".tiff"}:
            with tifffile.TiffFile(stream) as image:
                series = image.series[0]
                _check_shape(series.shape, series.dtype)
                array = series.asarray()
        else:
            raise ValueError("MS/HS cần NPY hoặc TIFF.")
        _check_shape(array.shape, array.dtype)
        array = as_chw(array, channels)
        if min(array.shape[1:]) < 2:
            raise ValueError("Mỗi chiều không gian MS/HS cần ít nhất 2 pixel.")
        # Feature extraction uses float32; reject values that overflow that domain.
        if not np.isfinite(array.astype(np.float32)).all():
            raise ValueError("Giá trị phổ vượt miền số float32.")
        return array
    except Exception as exc:
        raise ImageValidationError(f"Dữ liệu phổ không hợp lệ: {exc}", "INVALID_SPECTRAL_DATA") from exc
