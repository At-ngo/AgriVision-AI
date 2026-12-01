"""Descriptions of the actual project3 code paths, separate from measured data."""

BRANCHES = [
    ("RGB", "3 × 224 × 224", "ResNet18 → 512 đặc trưng → logits 3 lớp", "Nhánh thị giác chính; trọng số ImageNet khi huấn luyện."),
    ("HS", "125 × 32 × 32", "Pixel-SNV + sai phân bậc 1 → 249 kênh → CNN → 128 đặc trưng", "Conv 1×1: 249→64; Conv 3×3: 64→128→128; pooling, Linear, LayerNorm, GELU."),
    ("MS", "5 × 64 × 64", "5 kênh + NDVI/NDRE/GNDVI → 8 kênh → CNN → 64 đặc trưng", "Conv 3×3: 8→32→64; pooling, Linear, LayerNorm, GELU."),
    ("Spectral head", "128 + 64 = 192", "Linear 192→128→3", "Tạo logits bổ sung từ HS và MS."),
    ("Residual gate", "512 + 192 = 704", "Linear 704→64→1 → Sigmoid", "Học hệ số α trong [0,1] để điều tiết logits phổ."),
]

FEATURES = [
    ("HS: phổ trung bình và độ lệch chuẩn", 250, "125 + 125 trên vùng foreground từ chuẩn L2 theo pixel."),
    ("HS: sai phân phổ đã làm mượt", 239, "120 đạo hàm bậc 1 + 119 đạo hàm bậc 2; cửa sổ trượt 5 kênh."),
    ("HS: 25 nhóm phổ", 50, "25 trung bình + 25 độ lệch chuẩn."),
    ("HS: tỷ số chuẩn hóa từng cặp nhóm", 300, "25 × 24 / 2 cặp."),
    ("MS: phân vị và biến thiên không gian", 35, "25 phân vị + 5 gradient ngang + 5 gradient dọc."),
    ("MS: chỉ số thực vật", 15, "5 phân vị cho mỗi chỉ số NDVI, NDRE, GNDVI."),
    ("RGB: thống kê màu", 27, "15 phân vị RGB + 6 phân vị (R−G)/(R+G) + 6 phân vị (G−B)/(G+B)."),
]

PREPROCESSING = [
    ("RGB → SS-CFNet", "Resize 224×224, tensor [0,1], ImageNet mean [0.485,0.456,0.406], std [0.229,0.224,0.225]."),
    ("HS / MS → SS-CFNet", "Đổi về CHW; min/max trên toàn tensor, giữ nguyên số kênh; nhánh HS tiếp tục Pixel-SNV và sai phân."),
    ("RGB → SVM / LR", "Giá trị màu /255, không áp dụng chuẩn hóa ImageNet."),
    ("HS / MS → SVM / LR", "Đặc trưng chemometric lấy từ phổ gốc, sau đó StandardScaler của từng pipeline đã fit trên train."),
    ("HS 126 kênh", "Giữ 125 kênh đầu (0–124), cùng quy tắc nạp dữ liệu huấn luyện."),
    ("TTA khi phục vụ", "SS-CFNet chạy ảnh gốc, lật ngang và lật dọc; mỗi lượt lật đồng thời RGB/MS/HS, rồi lấy trung bình softmax."),
    ("Tăng cường khi huấn luyện", "get_transforms áp dụng lên RGB: lật ngang/dọc p=0.5, xoay ±15°, ColorJitter 0.2. Loader hiện tại không áp dụng các biến đổi này lên MS/HS."),
]

CONFIG_LABELS = {
    'MODEL_NAME': 'Backbone RGB', 'FUSION_TYPE': 'Kiểu hợp nhất', 'DROPOUT_P': 'Dropout',
    'LABEL_SMOOTHING': 'Label smoothing', 'BATCH_SIZE': 'Batch size', 'EPOCHS': 'Số epoch tối đa',
    'EARLY_STOPPING_PATIENCE': 'Early stopping patience', 'LR': 'LR cơ sở', 'HEAD_LR': 'LR các head / nhánh phổ',
    'BACKBONE_LR': 'LR backbone RGB', 'OPTIMIZER': 'Optimizer', 'WEIGHT_DECAY': 'Weight decay',
    'SCHEDULER': 'Scheduler', 'T_MAX': 'Cosine T_max', 'ETA_MIN': 'Cosine eta_min',
    'UNFREEZE_EPOCH': 'Unfreeze epoch', 'SAVE_BEST_METRIC': 'Tiêu chí lưu checkpoint', 'RGB_PRETRAINED': 'ImageNet pretrained khi train',
}
