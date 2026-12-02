"""HTTP boundary between the Streamlit UI and FastAPI service."""

import os

import httpx


class ApiError(RuntimeError):
    pass


def api_url():
    return os.environ.get("AGRIVISION_API_URL", "http://127.0.0.1:8000/api/v1").rstrip("/")


class ApiClient:
    def __init__(self, base_url=None, client=None):
        self.base_url = (base_url or api_url()).rstrip("/")
        self.client = client

    def _request(self, method, path, **kwargs):
        try:
            if self.client is not None:
                response = self.client.request(method, self.base_url + path, **kwargs)
            else:
                with httpx.Client(timeout=httpx.Timeout(120, connect=3), trust_env=False) as client:
                    response = client.request(method, self.base_url + path, **kwargs)
            if response.is_error:
                try:
                    message = response.json().get("error", {}).get("message")
                except (ValueError, AttributeError):
                    message = None
                raise ApiError(message or f"API trả lỗi HTTP {response.status_code}. Hãy thử lại hoặc kiểm tra máy chủ.")
            return response
        except httpx.TimeoutException as exc:
            raise ApiError("API phản hồi quá lâu. Hãy kiểm tra máy chủ rồi thử lại.") from exc
        except httpx.RequestError as exc:
            raise ApiError("Chưa kết nối được máy chủ phân tích. Khởi chạy hệ thống bằng python run.py rồi nhấn Kết nối lại.") from exc

    def _json(self, method, path, **kwargs):
        try:
            value = self._request(method, path, **kwargs).json()
            if not isinstance(value, dict):
                raise ValueError
            return value
        except (ValueError, TypeError) as exc:
            raise ApiError("Phản hồi API không đúng định dạng JSON.") from exc

    def status(self):
        health = self._json("GET", "/health", timeout=3)
        classes = self._json("GET", "/classes", timeout=3)
        required = {"supported_modes", "mock_mode", "active_model", "model_loaded"}
        if not required.issubset(health) or {c.get("name") for c in classes.get("classes", [])} != {"Health", "Other", "Rust"}:
            raise ApiError("Phiên bản API chưa tương thích. Hãy khởi động lại backend từ mã nguồn mới nhất.")
        return {"health": health, "classes": classes["classes"]}

    def predict(self, request):
        hs_file = next((file for file in request.files if file.source.modality == "HS"), None)
        if hs_file is None:
            raise ApiError("Cần dữ liệu siêu phổ HS (125 kênh) từ cảm biến UAV.")
        files = {"hs": (hs_file.source.name, hs_file.source.data, "application/octet-stream")}
        value = self._json("POST", "/predict", files=files)
        if value.get("success") is not True or not isinstance(value.get("data"), dict):
            error = value.get("error") or {}
            raise ApiError(error.get("message", "API chưa trả kết quả phân tích hợp lệ."))
        return value["data"]

    def experiments(self):
        return self._json("GET", "/experiments")

    def artifact(self, run_id, name):
        return self._request("GET", "/experiments/artifact", params={"run_id": run_id, "name": name}).content
