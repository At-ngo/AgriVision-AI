# AgriVision-AI · Giao diện người dùng

Streamlit là giao diện của hệ thống **UI → FastAPI → AI Core**. Giao diện gửi tệp gốc qua HTTP; không nạp checkpoint và không tự tạo xác suất. Giữ nguyên thiết kế tiếng Việt, font cục bộ và ba trang: Phân tích ảnh, Lịch sử, Mô hình & thực nghiệm.

Giao diện dùng nền xanh rừng tối, chữ ngà và điểm nhấn vàng đồng. Font Fraunces (normal/italic) và Be Vietnam Pro được đóng gói cục bộ. Hero cao 236px có đường cong 125 điểm minh họa, không phải dữ liệu phổ đo thực tế. Kết quả dùng ảnh RGB gốc, số tin cậy đếm lên và thanh xác suất chạy trong 700ms. `prefers-reduced-motion` tắt toàn bộ chuyển động; sidebar tự thu gọn trên màn hình nhỏ. Theme dùng chung trong `core/config.py` cho cả hai launcher.

Trong lúc chờ API, vùng kết quả hiển thị vệt quét trên ảnh RGB đang phân tích, phổ cường độ trung bình HS được chuẩn hóa tương đối và tín hiệu ba nhánh RGB/MS/HS. Trên điện thoại, khung chờ hiện giữa màn hình. Các ô tải và nút phân tích tạm khóa; khung chờ được thay ngay bằng kết quả hoặc lỗi có thể thử lại. Thanh chờ không gán phần trăm tiến độ và không kéo dài thời gian suy luận.

## Khởi chạy

Nên chạy cả hệ thống từ thư mục gốc theo [README](../README.md):

```powershell
.\.venv\Scripts\python.exe run.py
```

Nếu backend đã chạy, khởi chạy UI riêng:

```powershell
cd project2_ui
..\.venv\Scripts\python.exe run.py
```

Mặc định UI gọi `http://127.0.0.1:8000/api/v1`. Đổi địa chỉ bằng biến môi trường `AGRIVISION_API_URL` (gồm cả tiền tố API). Launcher gốc tự cấu hình biến này khi đổi cổng. Mở `http://localhost:8501`.

## Luồng sử dụng

1. Thanh bên báo kết nối, chế độ thật/giả lập và tên mô hình đang phục vụ. Nhấn **Kết nối lại** sau khi khởi động lại backend.
2. UI nhận đầu vào duy nhất là tệp **siêu phổ HS từ cảm biến UAV**, tự động tiền xử lý tái tạo **MS (5 kênh)** + **RGB** và phân tích bằng mô hình đa phương thức (**HS + MS + RGB**).
3. Tải lên tệp HS (`.tif`, `.tiff` hoặc `.npy`), xem trước ảnh RGB và các kênh phổ MS/HS được tái tạo tự động rồi nhấn **Phân tích ảnh**. Lỗi API hiện ngay ở vùng thao tác; không tạo kết quả hoặc lịch sử khi thất bại.
4. Kết quả gồm nhãn, xác suất từng lớp, tên mô hình, độ trễ, thông tin tham khảo từ API và JSON tải xuống. Tên lớp lấy theo định danh `Health`, `Other`, `Rust`; không suy ra nhãn bằng vị trí tùy ý.
5. Lịch sử giữ tối đa 100 lượt và ảnh thu nhỏ trong phiên. Có thể lọc, xem lại, xóa hoặc xuất CSV UTF-8 BOM/JSON. Đóng/tải lại phiên có thể mất lịch sử.
6. **Mô hình & thực nghiệm** mặc định đọc catalog và báo cáo từ AI Core qua API. Chọn lần chạy để xem lịch sử huấn luyện, classification report, confusion matrix. Thiếu tệp được báo rõ, không thay bằng số liệu mẫu.

## Đầu vào và tiền xử lý

| Nguồn | Định dạng | Giới hạn mặc định |
|---|---|---|
| HS (Cảm biến UAV) | NPY/TIF/TIFF | 50 MB, đúng 125 kênh (450–950nm) |

HS nhận CHW hoặc HWC (ưu tiên CHW khi cả hai cùng khớp), mảng số thực/nguyên hữu hạn, tối đa 128 MB sau giải mã, mỗi chiều không gian ít nhất 2 pixel. NPY không cho phép pickle/object. Hệ thống tự động kiểm tra kích thước không gian của HS (`64×64` hoặc `32×32`) để sinh ra MS (`5×64×64`) và RGB (`64×64×3`) khớp chuẩn huấn luyện trước khi chuẩn hóa HS về `32×32` đưa vào mô hình.

TIFF HS có 126 kênh trong bộ gốc được đọc bằng 125 kênh đầu, giống huấn luyện. Bộ validation có nhãn đang nằm tại `../project3_model/AI-for-Agriculture-2026/Data/seed42_val20/validation`; đáp án là `ground_truth.csv` trong thư mục đó.

Preview phổ dùng giãn tương phản 2–98% để xem, không thay đổi dữ liệu gửi API. API dùng giá trị phổ gốc cho 916 đặc trưng chemometric; chỉ nhánh DL dùng chuẩn hóa min/max như huấn luyện.

Giới hạn trên UI được đối chiếu `/health`; backend luôn kiểm tra lại. Giới hạn tải của Streamlit là 50 MB/tệp, kiểm tra RGB áp dụng mức thấp hơn. Tệp được gửi đến API đã cấu hình để suy luận và không được lưu xuống ổ đĩa bởi endpoint dự đoán.

## Checkpoint hiện có

`hybrid_ensemble_v6.joblib` chứa SVM + Logistic Regression, trọng số 0.3/0.5/0.2 và tham chiếu tới checkpoint SS-CFNet `.pth`. Khi có đủ hai tệp, API chạy **Hybrid Ensemble v6 · SS-CFNet + SVM + LR** với TTA ba lượt cho DL. HS toàn số 0 dùng xác suất SS-CFNet. Khi thiếu `.pth`, backend công khai chế độ Spectral Ensemble và từ chối HS toàn số 0.

Accuracy 73.33% và Macro F1 72.71% trong metadata là của **Hybrid đầy đủ trên validation**, không đại diện cho độ chính xác của chế độ Spectral Ensemble riêng.

Trang Mô hình & thực nghiệm đọc hồ sơ thực tế qua API: kiến trúc SS-CFNet v5, số tham số, 916 đặc trưng, cấu hình train, thống kê split và checksum. Để tái xuất báo cáo từ các checkpoint và dữ liệu hiện có (không huấn luyện lại), chạy từ gốc:

```powershell
.\.venv\Scripts\python.exe project3_model/AI-for-Agriculture-2026/export_experiment_report.py
```

Kết quả ở `project3_model/AI-for-Agriculture-2026/outputs/verified_project`. Năm lần kiểm định độc lập gồm SS-CFNet không TTA, SS-CFNet TTA, SVM, Logistic Regression và Hybrid. SVM/LR chỉ dùng 116 validation có HS khác 0; bảng so sánh có lựa chọn tập con chung để giữ cùng phạm vi. Hybrid tái lập 88/120 đúng; SS-CFNet không TTA tái lập 80/120 đúng. Lịch sử 19 epoch trích từ best checkpoint, không được coi là bằng chứng đã hoàn thành 100 epoch.

Báo cáo từng lớp, ma trận, 120 dòng đối chiếu và ZIP tải xuống đều lấy từ lần kiểm định đã chọn. API kiểm tra SHA-256 của cặp model trước khi đánh dấu báo cáo khớp model đang phục vụ. File báo cáo trong `outputs` và checkpoint không được đưa vào Git mặc định.

## Chế độ kiểm thử và báo cáo

`python run.py --mock` ở gốc bật API giả lập rõ ràng. Chỉ chế độ này cung cấp bộ ảnh mẫu và phổ tổng hợp trong UI. Kết quả được đánh dấu kiểm thử, không phải suy luận thật. Nguồn ảnh mẫu và giấy phép nằm tại [assets/ATTRIBUTION.md](assets/ATTRIBUTION.md).

Trang thực nghiệm có thêm lựa chọn **Tệp thực nghiệm của bạn** và **Số liệu minh họa** để thử các biểu đồ. Mỗi tệp tối đa 5 MB:

- `training_history.csv`: epoch nguyên dương duy nhất; train_loss/val_loss không âm; train_acc/val_acc trong 0–1.
- `*_classification_report.json`: sklearn classification report với đủ Health/Other/Rust.
- `*_confusion_matrix.csv`: nhãn hàng/cột đúng ba lớp; số đếm nguyên không âm.

Khi lấy qua API, giữ nguyên thư mục và prefix của từng lần chạy. Báo cáo `hybrid_v6_val_*` không tự gắn lịch sử của một mô hình DL khác.

## Kiểm thử

```powershell
# Từ thư mục gốc
.\.venv\Scripts\python.exe -m unittest discover -s project2_ui/tests -v
.\.venv\Scripts\python.exe -m pytest -c project1_api/pytest.ini project1_api/tests
```

`tests/browser_integration.py` kiểm tra luồng tải ba tệp → suy luận thật → JSON/lịch sử và màn hình 375px bằng Playwright, trên một hệ thống đang chạy. `tests/browser_smoke.py` dùng cho hệ thống được khởi chạy với `--mock`. Playwright/Chromium là công cụ kiểm thử bổ sung, không cần để chạy sản phẩm.

`python project2_ui/tests/browser_loading.py` (chạy từ gốc, cần API ở cổng 8000 và validation cục bộ) kiểm tra riêng trạng thái chờ bằng proxy chỉ dùng trong kiểm thử: desktop/mobile, giảm chuyển động, thành công, lỗi, thử lại và một request cho mỗi lần nhấn. UI thử dùng cổng 8502 và tự dừng sau kiểm tra.
