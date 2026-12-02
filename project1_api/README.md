# AgriVision-AI · Backend API

FastAPI kết nối `project2_ui` với checkpoint và mã suy luận của `project3_model/AI-for-Agriculture-2026`. Chạy `run.py` ở gốc để mở cả hai dịch vụ; hoặc từ thư mục này:

```powershell
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Cấu hình mô hình

Cấu hình đọc từ biến môi trường và `project1_api/.env`, độc lập thư mục chạy. Xem [.env.example](.env.example).

- `MOCK_MODE=false` mặc định: phục vụ checkpoint thật; thiếu model không tự tạo dự đoán giả.
- `MODEL_PATH`: mặc định checkpoint `hybrid_ensemble_v6.joblib` của AI Core. Có thể thay bằng checkpoint RGB/đa phương thức `.pth`.
- `MODEL_NAME`: tên kiến trúc của checkpoint PyTorch cũ chưa có metadata, mặc định `resnet18`. Checkpoint mới ưu tiên metadata `serving`.
- `RGB_MODEL_PATH`, `RGB_MODEL_NAME`: checkpoint RGB bổ sung, cho phép phục vụ RGB riêng cùng lúc với Ensemble đa phương thức.
- `DL_CHECKPOINT_PATH`: ghi đè đường dẫn SS-CFNet trong artifact Hybrid. Checkpoint thiếu thì phục vụ Spectral Ensemble SVM/LR và công khai cảnh báo.
- `DEVICE=auto|cpu|cuda`, `REPORTS_DIR`, `MAX_IMAGE_SIZE_MB=10`, `MAX_SPECTRAL_SIZE_MB=50`.
- `AGRIVISION_DEBUG=false`: dùng tên riêng để tránh biến DEBUG của môi trường phát triển.

Đường dẫn checkpoint tương đối được tìm trong `project1_api`, AI Core và gốc dự án. Chỉ nạp checkpoint cục bộ tin cậy; không nhận model qua HTTP. Kiến trúc PyTorch phải khớp toàn bộ state dict, không nạp thiếu rồi phục vụ trọng số ngẫu nhiên. Không tải pretrained weights khi khởi động inference.

Checkpoint đi kèm chỉ có SVM/LR đã fit, thiếu file SS-CFNet. Spectral Ensemble dùng trọng số 0.5 và 0.2 chuẩn hóa về tổng 1. Khi có DL đầy đủ: 30% SS-CFNet với original/hflip/vflip TTA, 50% SVM, 20% LR. HS toàn số 0 chuyển hoàn toàn qua DL khi DL khả dụng; nếu không, trả lỗi đầu vào. Chỉ số 73.33% Accuracy / 72.71% Macro F1 trong artifact thuộc Hybrid đầy đủ, không thuộc chế độ SVM/LR riêng.

## Hợp đồng HTTP

Tiền tố mặc định `/api/v1`. Swagger: `/docs`.

### GET /health

Trả `status`, `model_loaded`, `mock_mode`, `active_model`, `device`, `version`, `supported_modes`, `class_names`, giới hạn RGB/phổ và `warnings`. Không có model: `status=degraded`, `supported_modes=[]`. API vẫn chạy để UI giải thích trạng thái và đọc báo cáo.

### GET /classes

Danh mục Health/Other/Rust với tên tiếng Việt và mô tả. Hậu xử lý dựa trên `class_to_idx` của checkpoint; mặc định checkpoint cũ dùng Health=0, Other=1, Rust=2. UI đọc xác suất theo tên lớp.

### POST /predict

`multipart/form-data`:

| Trường | Nội dung |
|---|---|
| `hs` | HS từ cảm biến UAV (125 kênh, 450–950nm), NPY/TIF/TIFF, bắt buộc, tối đa 50 MB |

Chỉ cần gửi duy nhất tệp `hs` thu từ cảm biến UAV (`32×32` hoặc `64×64`). Backend tự động kiểm tra độ phân giải không gian:
- Nếu `HS` là `64×64`: trích xuất trực tiếp `MS` (`5×64×64`, các kênh `[8, 25, 50, 72, 96]`) và `RGB` (`64×64×3`, giãn tương phản phân vị `2–98%` từng kênh `[50, 25, 8]`), sau đó nén `HS` xuống `32×32` bằng `bilinear antialias` để khớp đầu vào mô hình.
- Nếu `HS` là `32×32`: khôi phục không gian lên `64×64` bằng chiếu ngược lặp `IBP` + bù tần số cao `Nullspace HF` để tạo `MS` (`5×64×64`) và `RGB` (`64×64×3`), rồi kết hợp với `HS` (`125×32×32`) đưa vào mô hình nhận diện.

Chấp nhận mảng CHW/HWC, kiểm tra dung lượng, header mảng trước giải mã, số kênh, giá trị hữu hạn và kích thước không gian. Tệp không được lưu xuống ổ đĩa bởi endpoint.

Ngoại lệ theo dữ liệu nguồn: HS 126 kênh được giữ 125 kênh đầu, đúng quy trình huấn luyện; không tự cắt số kênh tùy ý ở các định dạng khác.

Phản hồi thành công:

```json
{
  "success": true,
  "data": {
    "prediction": "Rust",
    "confidence": 0.7,
    "probabilities": {"Health": 0.1, "Other": 0.2, "Rust": 0.7},
    "diagnosis": {"vi_name": "Bệnh rỉ sắt", "severity": "High", "recommendation": "..."},
    "inference_time_ms": 12.3,
    "model_name": "Spectral Ensemble · SVM + LR",
    "mock_mode": false,
    "mode": "multimodal",
    "warnings": []
  },
  "error": null
}
```

Ví dụ trên chỉ mô tả schema. Lỗi chuẩn hóa thành `success=false`, `data=null`, `error={code,message}`; HTTP 400 cho đầu vào sai, 413 cho tệp quá lớn, 503 cho chế độ chưa có model, 500 cho lỗi suy luận. Mock chỉ bật tường minh bằng `MOCK_MODE=true` và trả `data.mock_mode=true`.

### GET /experiments

Liệt kê báo cáo trong `REPORTS_DIR`, nhóm theo thư mục và prefix (`final_val`, `hybrid_v6_val`, …). `checkpoint_metrics` chứa metadata đánh giá có sẵn, kèm `metrics_scope` giải thích phạm vi. Không trộn history của DL vào báo cáo Hybrid.

`runtime` phản ánh model đang nạp, thiết bị, các thành phần và trọng số. `project` đọc hồ sơ được xuất tại `verified_project/project_overview.json`: dataset, checkpoint, cấu hình, thống kê tham số và các lần đánh giá. `matches_active_checkpoint` so SHA-256 với cả hai artifact đang phục vụ; thiếu/sai checkpoint sẽ trả false. Không nạp lại `.pth` hoặc huấn luyện khi đọc báo cáo. `run_metadata.json` của từng thư mục bổ sung nhãn và phạm vi mẫu cho catalog.

### GET /experiments/artifact?run_id=...&name=...

Tải một artifact trong catalog, tối đa 5 MB. Tên chuẩn cho UI là `training_history.csv`, `final_val_classification_report.json`, `final_val_confusion_matrix.csv`, `validation_predictions.csv`; catalog giữ tên nguồn thật. Chỉ cho đọc artifact đã liệt kê, không chấp nhận đường dẫn tùy ý hoặc traversal.

## Liên kết với huấn luyện

`src/inference.py` sử dụng trực tiếp factory kiến trúc trong `src/models`. `src/modules/spectral.py` là tiền xử lý và trích xuất 916 đặc trưng dùng chung cho training và serving. Nhánh spectral ML dùng dữ liệu gốc; nhánh DL dùng min/max normalization như dataset, RGB resize và ImageNet normalization. Trainer mới lưu `serving` metadata: tên kiến trúc, image size, fusion type, dropout và mapping lớp.

## Kiểm thử

Từ thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -m pytest -c project1_api/pytest.ini project1_api/tests
```

Có kiểm thử API, checkpoint, preprocessing, schema, benchmark và luồng tích hợp adapter UI → HTTP multipart → checkpoint thật. Các fixture RGB ngẫu nhiên chỉ kiểm tra khả năng nạp/suy luận, không chứng minh chất lượng mô hình trên dữ liệu thực tế.
