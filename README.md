# Pattern-Recognition
# Dự án: AgriVision-AI 🌾🤖

> **Intelligent Agricultural Image Classification & Decision Support Platform**  
> *Nền tảng Thị giác Máy tính Thông minh trong Phân loại và Giám sát Nông nghiệp*

Saigon University, Ho Chi Minh City, Vietnam<br/>
**2026 Phân tích và nhận dạng mẫu**<br/>
**Instructor:** Nguyễn Thanh Phước

### Team Members

| No. | Full Name | Student ID |
|:---:|-----------|:----------:|
| 1 | Ngô Đông Ất | 3123410014 |
| 2 | Nguyễn Đăng Khoa | 3123410169 |
| 3 | Lê Thanh Phát | 3123410258 |

**Target:** Xây dựng nền tảng thị giác máy tính thông minh phân loại hình ảnh nông nghiệp, kết hợp nghiên cứu mô hình học sâu (Deep Learning) và triển khai ứng dụng thực tế.

## Personal information
**Nguyễn Thanh Phước**<br/>
**Saigon University, Vietnam**<br/>

---

## 📌 Giới thiệu Tổng quan (Overview)

**AgriVision-AI** là giải pháp phần mềm ứng dụng Trí tuệ Nhân tạo (Deep Learning) toàn diện phục vụ lĩnh vực nông nghiệp hiện đại. Hệ thống được thiết kế theo kiến trúc module hóa từ khâu nghiên cứu, huấn luyện mô hình học sâu cho đến khâu triển khai thành sản phẩm phần mềm thực tế với API serving và giao diện trực quan cho người dùng cuối.

---

## 🏛 Kiến trúc Hệ thống (System Architecture)

Dự án được đóng gói trọn gói bao gồm 3 phân hệ chính:

```text
AgriVision-AI/
├── project1_api/        # [Backend] RESTful API phục vụ suy luận mô hình (Model Serving)
│   ├── app/
│   │   ├── main.py          # FastAPI application entrypoint
│   │   ├── model_loader.py  # Quản lý nạp checkpoint và tối ưu hóa bộ nhớ
│   │   ├── predict.py       # Logic tiền xử lý và inference
│   │   └── schemas.py       # Pydantic schemas (Request / Response validation)
│   └── requirements.txt
│
├── project2_ui/         # [Frontend] Giao diện ứng dụng người dùng tương tác
│   ├── app.py               # Ứng dụng Web trực quan (Dashboard phân tích ảnh nông nghiệp)
│   └── requirements.txt
│
├── project3_model/      # [AI Core] Pipeline nghiên cứu & huấn luyện Deep Learning
│   └── AI-for-Agriculture-2026/  # Pipeline PyTorch, late-fusion, experiment tracking
│
└── README.md            # Tài liệu tổng quan sản phẩm
```

---

## 🚀 Các tính năng chính (Key Features)

- **AI Core mạnh mẽ:** Tích hợp các kiến trúc mạng nơ-ron tiên tiến (ConvNeXt, ResNet, EfficientNet) hỗ trợ cả dữ liệu ảnh quang học (RGB) lẫn đa phổ (Multimodal).
- **Backend API chuẩn công nghiệp:** Xây dựng trên nền tảng FastAPI với tài liệu Swagger tự động, độ trễ thấp, dễ dàng mở rộng và tích hợp vào các hệ thống IoT/Smart Farming.
- **Giao diện Web tương tác:** Streamlit gọi FastAPI để phân loại, hiển thị xác suất, mô hình và độ trễ; hỗ trợ xem kênh phổ, lịch sử, xuất JSON/CSV và đọc báo cáo từ AI Core.

---

## ⚙️ Hướng dẫn Khởi chạy (Quick Start)

Python 3.10–3.12. Từ thư mục gốc, tạo môi trường và chạy cả API lẫn UI:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

Mở **http://localhost:8501**; tài liệu API tại **http://localhost:8000/docs**. `Ctrl+C` dừng cả hai dịch vụ. Đổi cổng bằng `--api-port 8001 --ui-port 8502`. Launcher kiểm tra cổng, chờ API sẵn sàng rồi mới mở dịch vụ UI.

Luồng hệ thống: `project3_model` huấn luyện, xuất checkpoint/báo cáo → `project1_api` nạp mô hình, kiểm tra dữ liệu, suy luận → `project2_ui` gửi tệp và trình bày kết quả. API dùng trực tiếp mã kiến trúc/đặc trưng trong AI Core, không sao chép một mô hình khác.

Dữ liệu local đã chuyển sang bộ chia sẵn từ [Drive](https://drive.google.com/drive/folders/1a7OE_OZG2wfGU7VjhK_AMqB5bcw0ReDe), tại `project3_model/AI-for-Agriculture-2026/Data/seed42_val20`: **480 train, 120 validation có nhãn và 300 val không nhãn**. Dùng `validation/ground_truth.csv` để đối chiếu từng ảnh; manifest gốc và thông tin nguồn được giữ trong `project3_model/AI-for-Agriculture-2026/splits/seed42_val20/`. Pipeline dùng đúng split vật lý, không chia lại tập train.

**Trạng thái checkpoint:** repository có `hybrid_ensemble_v6.joblib` chứa SVM và Logistic Regression, chưa có checkpoint SS-CFNet mà artifact tham chiếu. Mặc định hệ thống chạy **suy luận thật ở chế độ Spectral Ensemble (SVM + LR)** với RGB + MS + HS, trọng số 0.5/0.2 được chuẩn hóa lại. Đây chưa phải Hybrid v6 đầy đủ; metadata Accuracy 73.33% / Macro F1 72.71% chỉ thuộc Hybrid đầy đủ trên validation. Không gán các chỉ số đó cho chế độ Spectral Ensemble.

Để bật Hybrid đầy đủ, đặt checkpoint SS-CFNet đã huấn luyện vào đường dẫn `dl_checkpoint` trong artifact hoặc cấu hình `DL_CHECKPOINT_PATH`. Để bật RGB riêng, cấu hình `RGB_MODEL_PATH` và `RGB_MODEL_NAME` đúng checkpoint. Sao chép `project1_api/.env.example` thành `project1_api/.env` nếu cần tùy chỉnh. Đường dẫn mặc định độc lập thư mục chạy; `.env` luôn đọc từ `project1_api`.

UI đọc `/api/v1/health` để chỉ bật chế độ có checkpoint. Thiếu model trả `503`, dữ liệu sai trả `400/413`; không tự chuyển sang dự đoán giả lập. Muốn kiểm thử kết nối bằng dữ liệu giả, chạy `run.py --mock`; UI đánh dấu rõ kết quả và cho phép chọn bộ mẫu.

| Đầu vào | Định dạng | Giới hạn mặc định |
|---|---|---|
| HS (Cảm biến UAV) | NPY/TIF/TIFF | 125 kênh (450–950nm), 50 MB |

Hệ thống chỉ yêu cầu tải lên **1 tệp siêu phổ HS** thu từ cảm biến UAV (hỗ trợ cả `32×32` và `64×64`, CHW hoặc HWC, tối đa 128 MB sau giải mã):
- Nếu `HS` có độ phân giải `64×64`: hệ thống trích xuất trực tiếp đa phổ `MS` (`5×64×64`, các kênh `[8, 25, 50, 72, 96]`) và ảnh màu chuẩn `RGB` (`64×64×3`, giãn tương phản phân vị `2–98%` từng kênh `[50, 25, 8]`), sau đó nén `HS` xuống `32×32` để khớp đầu vào mô hình.
- Nếu `HS` có độ phân giải `32×32` (như tệp `/HS` trong dataset): hệ thống nâng phân giải không gian lên `64×64` bằng chiếu ngược lặp `IBP` + bù tần số cao `Nullspace HF` để tái tạo `MS` (`5×64×64`) và `RGB` (`64×64×3`), rồi đưa tổ hợp `HS (32×32) + MS (64×64) + RGB (64×64)` vào mô hình nhận diện.

Một số TIFF HS gốc có 126 kênh; hệ thống giữ 125 kênh đầu theo pipeline huấn luyện. Bốn mẫu validation có HS toàn số 0 cần checkpoint SS-CFNet để fallback; chế độ Spectral Ensemble riêng chưa phân tích được các mẫu đó.

API cung cấp `/api/v1/experiments` và `/api/v1/experiments/artifact` để UI đọc báo cáo từ `project3_model/AI-for-Agriculture-2026/outputs`, giữ nguyên danh tính từng lần chạy. Cấu hình `REPORTS_DIR` để dùng thư mục thực nghiệm khác. Khi chưa có báo cáo, UI hiển thị trạng thái chờ, không thay bằng số liệu mẫu.

Kiểm thử từ gốc:

```powershell
.\.venv\Scripts\python.exe -m pytest -c project1_api/pytest.ini project1_api/tests
.\.venv\Scripts\python.exe -m unittest discover -s project2_ui/tests -v
```

Kiểm thử tích hợp đi qua adapter UI → multipart API → checkpoint thật, bao gồm nhãn, xác suất, xuất kết quả, dữ liệu lỗi và báo cáo thực nghiệm. Hướng dẫn UI: [project2_ui/README.md](project2_ui/README.md); hợp đồng API: [project1_api/README.md](project1_api/README.md).

### Chạy từng dịch vụ riêng

### 1. Khởi chạy Backend API (`project1_api`)
```bash
cd project1_api
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
*Tài liệu API Swagger UI:* Truy cập `http://localhost:8000/docs`

### 2. Khởi chạy Giao diện Người dùng (`project2_ui`)
```bash
cd project2_ui
pip install -r requirements.txt
python run.py
```
*Giao diện Web:* Mở trình duyệt tại `http://localhost:8501`

Khi UI chạy riêng, đặt `AGRIVISION_API_URL` nếu backend khác địa chỉ mặc định `http://127.0.0.1:8000/api/v1`.

---

## 📄 Bản quyền & Tác giả (License & Credits)
- **Tên sản phẩm:** AgriVision-AI
- **Đơn vị phát triển:** IT SGU - Khoa Công nghệ Thông tin, Trường Đại học Sài Gòn
