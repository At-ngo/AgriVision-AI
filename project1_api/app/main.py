"""
AgriVision-AI Backend REST API Main Application.
Khởi tạo ứng dụng FastAPI, cấu hình CORS Middleware, Lifespan và các Endpoints chuẩn.
Tuân thủ Task 5.1, 5.2, 5.3 theo tài liệu project1_api/PLAN.md và docs/system_architecture.md.
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional
from pathlib import Path

from fastapi.concurrency import run_in_threadpool
from app.uploads import read_upload, decode_rgb, decode_spectral

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from app.config import settings
from app.model_loader import get_model_manager
from app.predict import ImageValidationError
from app.schemas import (
    ClassInfoResponse,
    DEFAULT_CLASSES_INFO,
    ErrorDetail,
    HealthResponse,
    PredictResponse,
)

# Thiết lập Logger cho API
logger = logging.getLogger("agrivision.api")
logging.basicConfig(level=logging.INFO)


# ==============================================================================
# Task 5.1: Lifespan Context Manager
# ==============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Quản lý vòng đời khởi động và tắt của ứng dụng FastAPI.
    - Startup: Tự động nạp mô hình vào bộ nhớ RAM/GPU.
    - Shutdown: Tự động giải phóng GPU cache và tài nguyên.
    """
    logger.info("=" * 60)
    logger.info(f"🌾 Khởi động dịch vụ {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"🌐 Lắng nghe tại: http://{settings.HOST}:{settings.PORT}")
    logger.info("=" * 60)

    # Nạp mô hình một lần duy nhất lúc khởi động
    manager = get_model_manager()
    manager.load_model()

    yield

    # Giải phóng tài nguyên khi tắt máy chủ
    logger.info("🛑 Đang tắt dịch vụ AgriVision-AI và giải phóng tài nguyên...")
    manager.unload_model()
    logger.info("✅ Dịch vụ đã tắt an toàn.")


# Khởi tạo FastAPI Application
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Hệ thống REST API chẩn đoán bệnh nông nghiệp qua ảnh lá cây "
        "dành cho phân hệ Giao diện người dùng (project2_ui - Khoa) "
        "dựa trên mô hình học sâu từ (project3_model - Phát)."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=[
        {
            "name": "System",
            "description": "Kiểm tra tình trạng sức khỏe server và thông số phần cứng.",
        },
        {
            "name": "Agricultural Knowledge",
            "description": "Danh mục các lớp bệnh và tri thức nhận diện cây trồng.",
        },
        {
            "name": "Diagnosis & Inference",
            "description": "Tiếp nhận ảnh lá cây và trả về kết quả chẩn đoán bệnh.",
        },
    ],
)

# Cấu hình CORS Middleware cho phép Streamlit Frontend gọi chéo nguồn
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# Task 5.3: Global Exception Handlers (Xử Lý Ngoại Lệ Toàn Cục)
# ==============================================================================

@app.exception_handler(ImageValidationError)
async def handle_image_validation_error(request: Request, exc: ImageValidationError):
    """Bắt các lỗi định dạng ảnh, tệp hỏng hoặc vượt quá dung lượng quy định."""
    status_code = (
        status.HTTP_413_CONTENT_TOO_LARGE
        if exc.code == "PAYLOAD_TOO_LARGE"
        else status.HTTP_400_BAD_REQUEST
    )

    logger.warning(f"Lỗi kiểm tra tệp ảnh: [{exc.code}] {exc.message}")

    response_body = PredictResponse(
        success=False,
        data=None,
        error=ErrorDetail(code=exc.code, message=exc.message),
    )
    return JSONResponse(status_code=status_code, content=response_body.model_dump())


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(request: Request, exc: RequestValidationError):
    """Bắt lỗi dữ liệu request không đúng định dạng schema FastAPI."""
    logger.warning(f"Lỗi cú pháp yêu cầu (Validation): {str(exc)}")

    response_body = PredictResponse(
        success=False,
        data=None,
        error=ErrorDetail(
            code="INVALID_REQUEST_DATA",
            message="Dữ liệu gửi lên không đúng định dạng yêu cầu. Vui lòng kiểm tra lại trường tệp tin.",
        ),
    )
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=response_body.model_dump(),
    )


@app.exception_handler(HTTPException)
async def handle_http_exception(request: Request, exc: HTTPException):
    """Bắt các lỗi HTTP nội bộ."""
    response_body = PredictResponse(
        success=False,
        data=None,
        error=ErrorDetail(
            code="HTTP_ERROR",
            message=str(exc.detail),
        ),
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=response_body.model_dump(),
    )


@app.exception_handler(Exception)
async def handle_uncaught_exception(request: Request, exc: Exception):
    """Bắt mọi ngoại lệ chưa được xử lý để tránh trả về lỗi 500 thô."""
    logger.error(f"Ngoại lệ không xác định (Internal Server Error): {str(exc)}", exc_info=True)

    response_body = PredictResponse(
        success=False,
        data=None,
        error=ErrorDetail(
            code="INTERNAL_SERVER_ERROR",
            message="Đã xảy ra sự cố nội bộ trên máy chủ khi phân tích ảnh. Vui lòng thử lại sau.",
        ),
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=response_body.model_dump(),
    )


# ==============================================================================
# Task 5.2: Triển Khai Các Endpoints Chuẩn
# ==============================================================================

@app.get(
    "/",
    include_in_schema=False,
)
async def root_redirect():
    """Điều hướng tự động từ trang chủ sang tài liệu Swagger UI tương tác."""
    return RedirectResponse(url="/docs")


@app.get(
    f"{settings.API_V1_PREFIX}/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Kiểm tra tình trạng sức khỏe máy chủ",
    description="Trả về thông tin kết nối, trạng thái tải mô hình, thiết bị phần cứng đang phục vụ và cờ mock_mode.",
)
async def health_check():
    """Endpoint GET /api/v1/health theo đúng API Contract."""
    manager = get_model_manager()
    status_info = manager.get_status_info()

    return HealthResponse(
        status="healthy" if status_info["supported_modes"] else "degraded",
        **status_info,
        class_names=list(manager.model.classes) if manager.model else list(settings.CLASS_NAMES),
        max_image_size_mb=settings.MAX_IMAGE_SIZE_MB,
        max_spectral_size_mb=settings.MAX_SPECTRAL_SIZE_MB,
        version=settings.APP_VERSION,
    )


@app.get(
    f"{settings.API_V1_PREFIX}/classes",
    response_model=ClassInfoResponse,
    tags=["Agricultural Knowledge"],
    summary="Danh mục các lớp bệnh được mô hình hỗ trợ",
    description="Cung cấp danh sách 3 lớp bệnh (Health, Rust, Other) kèm tên tiếng Việt và mô tả đặc điểm nhận diện.",
)
async def get_classes():
    """Endpoint GET /api/v1/classes phục vụ thông tin nhãn cho UI."""
    return ClassInfoResponse(
        classes=DEFAULT_CLASSES_INFO,
        total=len(DEFAULT_CLASSES_INFO),
    )


@app.post(
    f"{settings.API_V1_PREFIX}/predict",
    response_model=PredictResponse,
    tags=["Diagnosis & Inference"],
    summary="Phân loại RGB hoặc RGB + MS + HS",
)
async def predict_disease(
    file: UploadFile = File(..., description="Ảnh RGB PNG/JPEG, tối đa 10 MB"),
    ms: Optional[UploadFile] = File(None, description="MS: NPY/TIFF, 5 kênh"),
    hs: Optional[UploadFile] = File(None, description="HS: NPY/TIFF, 125 kênh"),
):
    mode = "multimodal" if ms is not None or hs is not None else "rgb"
    if mode == "multimodal" and (ms is None or hs is None):
        raise ImageValidationError("Chế độ kết hợp cần đủ RGB, MS và HS.", "INCOMPLETE_BUNDLE")
    rgb_data = await read_upload(file, settings.MAX_IMAGE_SIZE_MB)
    rgb = await run_in_threadpool(decode_rgb, rgb_data, file.filename or "")
    ms_array, hs_array = None, None
    if mode == "multimodal":
        stems = {Path(upload.filename or "").stem.casefold() for upload in (file, ms, hs)}
        if len(stems) != 1:
            raise ImageValidationError("Ba tệp cần cùng tên gốc.", "MISMATCHED_BUNDLE")
        ms_data = await read_upload(ms, settings.MAX_SPECTRAL_SIZE_MB)
        hs_data = await read_upload(hs, settings.MAX_SPECTRAL_SIZE_MB)
        ms_array = await run_in_threadpool(decode_spectral, ms_data, ms.filename or "", 5)
        hs_array = await run_in_threadpool(decode_spectral, hs_data, hs.filename or "", 125)
    manager = get_model_manager()
    if mode not in manager.supported_modes:
        return JSONResponse(status_code=503, content=PredictResponse(
            success=False, error=ErrorDetail(code="MODEL_UNAVAILABLE",
                message=f"Chưa có checkpoint hỗ trợ {mode}. Kiểm tra trạng thái mô hình trên giao diện.")
        ).model_dump())
    try:
        result = await run_in_threadpool(manager.predict_files, rgb, mode, ms_array, hs_array)
        return PredictResponse(success=True, data=result)
    except ValueError as exc:
        raise ImageValidationError(str(exc), "INVALID_MODEL_INPUT") from exc


from app.reports import router as reports_router
app.include_router(reports_router, prefix=settings.API_V1_PREFIX)
