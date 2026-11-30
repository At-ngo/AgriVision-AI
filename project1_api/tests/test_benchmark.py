"""Automated latency benchmark test (Task 6.2)."""

import pytest
from tests.benchmark_latency import run_benchmark


def test_latency_benchmark_cpu_target():
    """Kiểm tra thời gian suy luận trên CPU đạt chuẩn < 100ms / ảnh theo PLAN.md."""
    results = run_benchmark(
        num_warmup=5,
        num_iterations=20,
        model_name="resnet18",
        device_name="cpu",
    )

    inference_mean = results["inference"]["mean"]
    e2e_mean = results["end_to_end"]["mean"]
    preprocess_mean = results["preprocessing"]["mean"]
    postprocess_mean = results["postprocessing"]["mean"]

    # Tiêu chí hoàn thành (DoD) từ PLAN.md
    assert inference_mean < 100.0, f"Độ trễ inference CPU ({inference_mean:.2f}ms) vượt quá 100ms!"
    assert preprocess_mean < 30.0, f"Độ trễ preprocessing ({preprocess_mean:.2f}ms) quá cao!"
    assert postprocess_mean < 5.0, f"Độ trễ postprocessing ({postprocess_mean:.2f}ms) quá cao!"
    assert e2e_mean < 120.0, f"Độ trễ toàn trình ({e2e_mean:.2f}ms) vượt quá ngưỡng!"
