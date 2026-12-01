# Fixed split from the supplied Drive dataset

Nguồn: [AI-for-Agriculture-2026 trên Drive](https://drive.google.com/drive/folders/1a7OE_OZG2wfGU7VjhK_AMqB5bcw0ReDe), bộ `data_split/seed42_val20`.

Manifest và summary trong thư mục này được copy từ bản nén Drive, giữ nguyên tên tệp, thứ tự dòng và nhãn `train`/`validation`. Không sinh lại danh sách bằng random seed.

- `split_manifest.csv`: 600 dòng — 480 train, 120 validation, 40 validation mỗi lớp.
- `split_summary.csv`: số mẫu từng lớp từ Drive.
- `SOURCE.json`: nguồn tải và checksum của archive/manifest.
- `CHECKPOINT_DATA_AUDIT.json`: đối chiếu 461 mẫu train có HS khác 0 với scaler SVM/LR và toàn bộ 374 support vector trong checkpoint hiện có. Các kiểm tra này khớp; checkpoint SS-CFNet chưa có để đối chiếu.

Dữ liệu vật lý đang dùng:

```text
Data/seed42_val20/
  train/{RGB,MS,HS}/       # 480 mẫu có nhãn
  validation/{RGB,MS,HS}/  # 120 mẫu có nhãn
  validation/ground_truth.csv
  val/{RGB,MS,HS}/         # 300 mẫu không nhãn để nộp Kaggle
  split_manifest.csv
  split_summary.csv
```

Đường dẫn `Data/` tính từ thư mục AI Core. Để so đáp án trên giao diện, chọn ba tệp cùng tên gốc từ `validation/RGB`, `validation/MS`, `validation/HS`, rồi tra tên RGB trong `validation/ground_truth.csv`.

`paths_local.yaml` và launcher `run.ps1` đã trỏ sang bộ này. Mã huấn luyện thường và Hybrid đều đọc đúng phần validation vật lý, kiểm tra manifest trước khi chạy, không chia lại tập train đã có 480 mẫu.

Cả 2700 tệp ảnh trong archive đã được đối chiếu hash với dữ liệu Kaggle gốc trên máy. Bộ validation tái tạo trước đây khớp toàn bộ 120 tên mẫu; bản cũ được lưu trong `Data/archive/validation_recreated_unverified`.

Nếu cần copy riêng phần validation ra vị trí khác, từ thư mục gốc repo:

```powershell
python project3_model/AI-for-Agriculture-2026/export_validation.py --data-dir "project3_model/AI-for-Agriculture-2026/Data/seed42_val20" --output "project3_model/AI-for-Agriculture-2026/Data/validation_export"
```

Công cụ dùng manifest gốc trong thư mục này, copy ba modality và tạo `ground_truth.csv`; không di chuyển dữ liệu nguồn. Nó từ chối thư mục đích đã tồn tại. Chế độ `--recreate` chỉ dành cho trường hợp mất manifest của một bộ dữ liệu khác; không dùng để thay thế manifest Drive đang có.

Có 4 mẫu validation HS toàn số 0. Các mẫu này cần checkpoint SS-CFNet cho cơ chế zero-HS fallback của Hybrid đầy đủ; Spectral Ensemble riêng hiện trả lỗi rõ ràng.
