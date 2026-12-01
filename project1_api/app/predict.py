"""
AgriVision-AI Image Processing & Inference Pipeline.
Chịu trách nhiệm tiền xử lý (Preprocessing), hậu xử lý (Postprocessing) và Mock Predict.
Tuân thủ Task 3.1 & Task 3.2 theo tài liệu project1_api/PLAN.md.
"""

import io
import time
import random
from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch
from torchvision import transforms
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import settings
from app.schemas import (
    PlantClass,
    PredictionData,
    DiagnosisDetail,
    DEFAULT_DIAGNOSIS_MAP,
)


# Bảng ánh xạ nhãn chuẩn hóa đồng bộ với project3_model (Phát)
# Đã trích xuất chính xác từ hybrid_ensemble_v6: {0: 'Health', 1: 'Other', 2: 'Rust'}
IDX_TO_CLASS: Dict[int, str] = {
    0: PlantClass.HEALTH.value,
    1: PlantClass.OTHER.value,
    2: PlantClass.RUST.value,
}

CLASS_TO_IDX: Dict[str, int] = {v: k for k, v in IDX_TO_CLASS.items()}

# ImageNet Normalization Constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ImageValidationError(Exception):
    """Ngoại lệ khi tệp ảnh đầu vào không hợp lệ hoặc vượt quá kích thước."""

    def __init__(self, message: str, code: str = "INVALID_IMAGE_FORMAT"):
        self.message = message
        self.code = code
        super().__init__(self.message)


# ==============================================================================
# Task 3.1: Tiền Xử Lý Ảnh (Preprocessing Pipeline)
# ==============================================================================

def validate_image(file_bytes: bytes) -> None:
    """
    Kiểm tra tính hợp lệ của tệp ảnh trước khi đưa vào pipeline xử lý.

    - Kiểm tra giới hạn dung lượng (mặc định tối đa 10MB).
    - Kiểm tra magic bytes nhận diện định dạng (JPEG, PNG).
    - Kiểm tra tính toàn vẹn của tệp bằng Pillow.

    Raises:
        ImageValidationError: Nếu ảnh bị hỏng, sai định dạng hoặc quá dung lượng.
    """
    if not file_bytes or len(file_bytes) == 0:
        raise ImageValidationError(
            message="Tệp tải lên rỗng hoặc không có dữ liệu.",
            code="EMPTY_FILE",
        )

    # 1. Kiểm tra dung lượng tệp
    max_bytes = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise ImageValidationError(
            message=f"Dung lượng tệp ảnh vượt quá giới hạn cho phép ({settings.MAX_IMAGE_SIZE_MB}MB).",
            code="PAYLOAD_TOO_LARGE",
        )

    # 2. Kiểm tra Magic Bytes đầu tệp
    # JPEG magic bytes: FF D8 FF
    # PNG magic bytes: 89 50 4E 47 0D 0A 1A 0A
    is_jpeg = file_bytes.startswith(b"\xff\xd8\xff")
    is_png = file_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    if not (is_jpeg or is_png):
        raise ImageValidationError(
            message="Chỉ chấp nhận định dạng ảnh JPG, JPEG hoặc PNG.",
            code="INVALID_IMAGE_FORMAT",
        )

    # 3. Kiểm tra tính toàn vẹn của tệp ảnh bằng Pillow
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise ImageValidationError(
            message="Tệp ảnh bị hỏng hoặc định dạng không thể đọc được.",
            code="CORRUPTED_IMAGE",
        ) from e


def get_image_transforms(img_size: int = 224) -> transforms.Compose:
    """
    Khởi tạo pipeline Torchvision Transform chuẩn cho mô hình nông nghiệp.
    Resize về kích thước vuông (img_size, img_size) và chuẩn hóa ImageNet.
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def preprocess_image(file_bytes: bytes, target_size: Optional[int] = None) -> torch.Tensor:
    """
    Biến đổi bytes ảnh từ request người dùng thành Tensor sẵn sàng suy luận.

    Quy trình:
    1. Gọi validate_image kiểm tra định dạng và kích thước.
    2. Đọc ảnh thành PIL.Image và chuyển đổi sang không gian màu RGB (3 channels).
    3. Áp dụng Resize (224x224), ToTensor [0.0, 1.0], Normalize ImageNet.
    4. Thêm chiều batch thông qua unsqueeze(0).

    Returns:
        torch.Tensor shape (1, 3, target_size, target_size), dtype float32.
    """
    validate_image(file_bytes)

    size = target_size or settings.INPUT_IMAGE_SIZE
    transform_pipeline = get_image_transforms(size)

    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    tensor = transform_pipeline(image)

    # Thêm batch dimension: (3, H, W) -> (1, 3, H, W)
    return tensor.unsqueeze(0)


# ==============================================================================
# Task 3.2: Hậu Xử Lý (Postprocessing Pipeline) & Knowledge Base
# ==============================================================================

def postprocess_output(
    logits_or_probs: Union[torch.Tensor, np.ndarray, list],
    inference_time_ms: float = 0.0,
    is_probabilities: bool = False,
    class_names=None,
) -> PredictionData:
    """
    Hậu xử lý đầu ra thô (raw logits hoặc probabilities) của mô hình học sâu.

    Quy trình:
    1. Áp dụng Softmax nếu đầu vào là raw logits.
    2. Xác định nhãn dự đoán có xác suất cao nhất (Top-1 Label) và độ tin cậy.
    3. Ánh xạ phân phối xác suất cả 3 lớp: Health, Other, Rust.
    4. Truy vấn Knowledge Base nông nghiệp để lấy thông tin chi tiết và khuyến nghị.

    Returns:
        PredictionData: Đối tượng kết quả chẩn đoán hoàn chỉnh theo API Contract.
    """
    # Chuẩn hóa về tensor 1D float
    if isinstance(logits_or_probs, torch.Tensor):
        vals = logits_or_probs.detach().cpu().squeeze()
        if not is_probabilities:
            probs = torch.softmax(vals, dim=0).numpy()
        else:
            probs = vals.numpy()
    elif isinstance(logits_or_probs, np.ndarray):
        arr = np.squeeze(logits_or_probs)
        if not is_probabilities:
            exp_arr = np.exp(arr - np.max(arr))
            probs = exp_arr / np.sum(exp_arr)
        else:
            probs = arr
    elif isinstance(logits_or_probs, list):
        arr = np.array(logits_or_probs, dtype=np.float32)
        if not is_probabilities:
            exp_arr = np.exp(arr - np.max(arr))
            probs = exp_arr / np.sum(exp_arr)
        else:
            probs = arr
    else:
        raise TypeError(f"Dữ liệu đầu ra không được hỗ trợ: {type(logits_or_probs)}")

    # Đảm bảo phân phối 3 lớp
    if len(probs) != 3:
        raise ValueError(f"Đầu ra mô hình cần đúng 3 lớp phân loại, nhưng nhận được {len(probs)}")

    # Lấy class có xác suất lớn nhất
    top_idx = int(np.argmax(probs))
    names = class_names or list(IDX_TO_CLASS.values())
    if len(names) != 3 or set(names) != set(IDX_TO_CLASS.values()):
        raise ValueError("Invalid class mapping")
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.isclose(sum(probs), 1, atol=1e-3):
        raise ValueError("Invalid model probabilities")
    top_label = names[top_idx]
    confidence = float(np.clip(probs[top_idx], 0.0, 1.0))

    # Xây dựng dictionary xác suất cho cả 3 lớp (làm tròn 4 chữ số thập phân)
    probabilities_dict: Dict[str, float] = {
        names[i]: round(float(probs[i]), 4)
        for i in range(3)
    }

    # Đảm bảo tổng xác suất bằng đúng 1.0 (chuẩn hóa vi sai làm tròn)
    total_p = sum(probabilities_dict.values())
    if total_p > 0:
        for k in probabilities_dict:
            probabilities_dict[k] = round(probabilities_dict[k] / total_p, 4)

    # Truy xuất tri thức nông nghiệp tương ứng
    diagnosis = DEFAULT_DIAGNOSIS_MAP.get(
        top_label,
        DEFAULT_DIAGNOSIS_MAP[PlantClass.OTHER.value],
    )

    return PredictionData(
        prediction=top_label,
        confidence=round(confidence, 4),
        probabilities=probabilities_dict,
        diagnosis=diagnosis,
        inference_time_ms=round(max(inference_time_ms, 0.0), 2),
    )


def mock_predict(seed: Optional[int] = None) -> PredictionData:
    """
    Tạo kết quả dự đoán giả lập (Mock Prediction) hợp lệ 100% theo API Contract.
    Hỗ trợ kiểm thử độc lập cho Frontend UI (Khoa) ngay cả khi chưa có model weights.

    Returns:
        PredictionData: Kết quả giả lập với phân phối xác suất ngẫu nhiên hợp lệ.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    start_time = time.perf_counter()

    # Chọn ngẫu nhiên 1 lớp làm nhãn chính (thường gặp nhất là Rust hoặc Health)
    chosen_label = random.choices(
        [PlantClass.RUST.value, PlantClass.HEALTH.value, PlantClass.OTHER.value],
        weights=[0.5, 0.3, 0.2],
        k=1,
    )[0]

    # Sinh xác suất cao cho nhãn được chọn (0.75 -> 0.98)
    main_conf = round(random.uniform(0.75, 0.98), 4)
    remaining = 1.0 - main_conf

    other_labels = [c for c in [PlantClass.HEALTH.value, PlantClass.RUST.value, PlantClass.OTHER.value] if c != chosen_label]
    p1 = round(random.uniform(0.01, remaining - 0.01), 4)
    p2 = round(remaining - p1, 4)

    probs_dict = {
        chosen_label: main_conf,
        other_labels[0]: max(p1, 0.001),
        other_labels[1]: max(p2, 0.001),
    }

    # Chuẩn hóa lại tổng = 1.0
    s = sum(probs_dict.values())
    for k in probs_dict:
        probs_dict[k] = round(probs_dict[k] / s, 4)

    diagnosis = DEFAULT_DIAGNOSIS_MAP[chosen_label]

    # Giả lập thời gian suy luận (15ms -> 45ms)
    elapsed_ms = (time.perf_counter() - start_time) * 1000 + random.uniform(15.0, 35.0)

    return PredictionData(
        prediction=chosen_label,
        confidence=round(probs_dict[chosen_label], 4),
        probabilities=probs_dict,
        diagnosis=diagnosis,
        inference_time_ms=round(elapsed_ms, 2),
    )
