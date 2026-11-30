"""
AgriVision-AI Latency Benchmarking Suite (Task 6.2).
Đo đạc độ trễ suy luận chi tiết của hệ thống API trên từng thành phần:
- Tiền xử lý (Preprocessing)
- Suy luận mô hình (Model Inference)
- Hậu xử lý & Knowledge Base (Postprocessing)
- Toàn trình End-to-End (Từ Bytes ảnh thô đến PredictionData)

Mục tiêu chuẩn theo PLAN.md:
- Thời gian inference trên CPU: < 100ms / ảnh
- Thời gian inference trên GPU (nếu có CUDA): < 25ms / ảnh
"""

import io
import os
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
from PIL import Image

# Đảm bảo import được module app khi chạy file độc lập
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.config import settings
from app.model_loader import build_rgb_architecture, get_model_manager
from app.predict import (
    preprocess_image,
    postprocess_output,
    validate_image,
    mock_predict,
)


def create_benchmark_image_bytes(size: Tuple[int, int] = (640, 480)) -> bytes:
    """Tạo bytes ảnh RGB chuẩn thực tế để đo đạc độ trễ."""
    img = Image.new("RGB", size, color=(80, 160, 90))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def run_benchmark(
    num_warmup: int = 10,
    num_iterations: int = 100,
    model_name: str = "resnet18",
    device_name: str = "cpu",
) -> Dict[str, Dict[str, float]]:
    """
    Thực hiện đo đạc benchmark chi tiết qua num_iterations vòng lặp.
    """
    device = torch.device(device_name)
    model = build_rgb_architecture(model_name, num_classes=3).to(device)
    model.eval()

    img_bytes = create_benchmark_image_bytes()

    # 1. Warm-up runs để ổn định CPU cache và PyTorch JIT
    print(f"🔥 Đang chạy {num_warmup} vòng Warm-up trên {device_name.upper()}...")
    with torch.inference_mode():
        for _ in range(num_warmup):
            t = preprocess_image(img_bytes).to(device)
            out = model(t)
            _ = postprocess_output(out)
            if device.type == "cuda":
                torch.cuda.synchronize()

    # 2. Đo đạc từng bước qua num_iterations
    preprocess_times: List[float] = []
    inference_times: List[float] = []
    postprocess_times: List[float] = []
    e2e_times: List[float] = []

    print(f"⚡ Đang thực hiện {num_iterations} lần đo đạc chi tiết...")

    with torch.inference_mode():
        for _ in range(num_iterations):
            # Toàn trình bắt đầu
            t_start_e2e = time.perf_counter()

            # Bước 1: Tiền xử lý
            t0 = time.perf_counter()
            tensor = preprocess_image(img_bytes).to(device)
            t_preprocess = (time.perf_counter() - t0) * 1000.0

            # Bước 2: Suy luận mô hình
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            logits = model(tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_inference = (time.perf_counter() - t1) * 1000.0

            # Bước 3: Hậu xử lý & Tra cứu Knowledge Base
            t2 = time.perf_counter()
            pred_data = postprocess_output(logits, inference_time_ms=t_inference)
            t_postprocess = (time.perf_counter() - t2) * 1000.0

            t_e2e = (time.perf_counter() - t_start_e2e) * 1000.0

            preprocess_times.append(t_preprocess)
            inference_times.append(t_inference)
            postprocess_times.append(t_postprocess)
            e2e_times.append(t_e2e)

    def calc_stats(times: List[float]) -> Dict[str, float]:
        arr = np.array(times)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    results = {
        "preprocessing": calc_stats(preprocess_times),
        "inference": calc_stats(inference_times),
        "postprocessing": calc_stats(postprocess_times),
        "end_to_end": calc_stats(e2e_times),
        "throughput_fps": float(1000.0 / np.mean(e2e_times)),
    }

    return results


def print_benchmark_report(results: Dict[str, Any], device_name: str, model_name: str) -> bool:
    """In bảng báo cáo trực quan và đánh giá theo mục tiêu DoD."""
    print("\n" + "=" * 78)
    print(f"📊 BÁO CÁO ĐO ĐẠC ĐỘ TRỄ SUY LUẬN (LATENCY BENCHMARK REPORT)")
    print(f"   Mô hình: {model_name} | Thiết bị: {device_name.upper()} | Mẫu ảnh: 640x480 RGB")
    print("=" * 78)

    headers = f"{'Giai đoạn (Stage)':<30} | {'Trung bình':<10} | {'Median (P50)':<12} | {'P95':<8} | {'Min - Max':<14}"
    print(headers)
    print("-" * 78)

    stages = [
        ("1. Tiền xử lý (Preprocessing)", results["preprocessing"]),
        ("2. Suy luận AI (Inference)", results["inference"]),
        ("3. Hậu xử lý (Postprocessing)", results["postprocessing"]),
        ("4. Toàn trình (End-to-End)", results["end_to_end"]),
    ]

    for name, stats in stages:
        min_max = f"{stats['min']:.1f} - {stats['max']:.1f} ms"
        print(
            f"{name:<30} | {stats['mean']:>7.2f} ms | {stats['median']:>9.2f} ms | {stats['p95']:>5.2f} ms | {min_max:<14}"
        )

    fps = results["throughput_fps"]
    print("-" * 78)
    print(f"🚀 Tốc độ xử lý toàn trình (Throughput): {fps:.1f} FPS (ảnh / giây)")

    # Đánh giá theo mục tiêu trong PLAN.md
    inf_mean = results["inference"]["mean"]
    target_ms = 25.0 if device_name == "cuda" else 100.0
    passed = inf_mean < target_ms

    print("=" * 78)
    if passed:
        print(f"✅ ĐẠT TIÊU CHUẨN (PASS): Độ trễ suy luận {inf_mean:.2f} ms < {target_ms:.1f} ms quy định trên {device_name.upper()}.")
    else:
        print(f"❌ CHƯA ĐẠT: Độ trễ suy luận {inf_mean:.2f} ms >= {target_ms:.1f} ms quy định trên {device_name.upper()}.")
    print("=" * 78 + "\n")

    return passed


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = run_benchmark(num_warmup=10, num_iterations=100, model_name="resnet18", device_name=device)
    print_benchmark_report(res, device_name=device, model_name="resnet18")
