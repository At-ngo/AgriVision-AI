from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
import streamlit as st

from components import page_header, processing_panel, render_result, result_placeholder, section_heading
from core.config import HISTORY_LIMIT, SAMPLE_LABELS
from core.data import InputError, InputFile, band_preview, decode_rgb, decode_spectral, validate_bundle
from core.samples import sample_bundle, sample_zip
from core.service import ApiAnalysisService, result_json
from core.api import ApiError, api_url


def remember_setting(name, key):
    value = st.session_state[key]
    if value is None:
        st.session_state[key] = st.session_state.analysis_settings.get(name, "Mẫu minh họa")
    else:
        st.session_state.analysis_settings[name] = value


def remember_upload(modality, key):
    uploaded = st.session_state[key]
    if uploaded is None:
        st.session_state.stored_uploads.pop(modality, None)
    else:
        st.session_state.stored_uploads[modality] = InputFile(uploaded.name, modality, uploaded.getvalue())


def reset_analysis():
    st.session_state.current_result = None
    st.session_state.input_signature = None
    st.session_state.stored_uploads = {}
    st.session_state.decoded_cache = {}
    st.session_state.input_epoch += 1
    st.session_state.analysis_pending = False
    st.session_state.analysis_error = None


def queue_analysis():
    st.session_state.analysis_pending = True
    st.session_state.analysis_error = None
    st.session_state.current_result = None


def decode(source):
    fingerprint = sha256(source.modality.encode() + source.name.encode() + source.data).hexdigest()
    cache = st.session_state.decoded_cache
    if fingerprint not in cache:
        for key in list(cache):
            if cache[key].source.modality == source.modality:
                del cache[key]
        cache[fingerprint] = decode_rgb(source) if source.modality == "RGB" else decode_spectral(source)
    return cache[fingerprint]


def show_preview(bundle, disabled=False):
    rgb_file = bundle.files[0]
    tabs = st.tabs(["Ảnh RGB", "Đa phổ · MS", "Siêu phổ · HS"])
    with tabs[0], st.container(key="preview_RGB"):
        st.image(rgb_file.array, width="stretch")
    for tab, file in zip(tabs[1:], bundle.files[1:]):
        with tab:
            index = st.slider("Kênh xem trước", 1, file.array.shape[0], 1,
                              key=f"band_{file.source.modality}_{st.session_state.input_epoch}", disabled=disabled)
            preview = band_preview(file.array, index - 1)
            rgb = np.stack([preview // 2, preview, preview * .6], axis=-1).astype("uint8")
            st.image(rgb, width="stretch")
            st.caption(f"{file.source.modality} · Kênh {index} · Màu giả, giãn tương phản 2–98% để xem trước; không thay đổi đầu vào.")
    m = rgb_file.metadata
    st.markdown(f'<div class="input-meta"><span>{m["width"]} × {m["height"]} px</span><span>RGB · 3 kênh</span><span>{m["bytes"] / 1024:.0f} KB</span></div>', unsafe_allow_html=True)
    st.caption(" · ".join(f'{f.source.modality}: {f.metadata["channels"]} kênh, {f.metadata["width"]} × {f.metadata["height"]} px' for f in bundle.files[1:]))
    if bundle.origin.startswith("sample:"):
        st.caption("Ảnh minh họa từ [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), chưa phải dataset của đồ án. MS/HS là mảng tổng hợp.")


def run_analysis(bundle):
    st.session_state.current_result = None
    try:
        result = ApiAnalysisService().analyze(bundle)
    except ApiError as exc:
        st.session_state.analysis_error = str(exc)
        return
    image = Image.fromarray(bundle.files[0].array)
    image.thumbnail((480, 320))
    preview = BytesIO()
    image.save(preview, "JPEG", quality=82)
    st.session_state.current_result = result
    st.session_state.history.insert(0, result)
    st.session_state.previews[result.id] = preview.getvalue()
    while len(st.session_state.history) > HISTORY_LIMIT:
        removed = st.session_state.history.pop()
        st.session_state.previews.pop(removed.id, None)


def render():
    page_header("Phân tích ảnh", "Phân tích ảnh nông nghiệp", "Kết hợp ảnh RGB, đa phổ MS và siêu phổ HS của cùng một mẫu để phân loại.")
    backend = st.session_state.backend
    health = backend.get("health", {})
    mode = "multimodal"
    supported = mode in health.get("supported_modes", [])
    pending = st.session_state.analysis_pending
    if not backend.get("available"):
        st.info("Chưa kết nối máy chủ phân tích. Khởi chạy hệ thống, sau đó nhấn Kết nối lại ở thanh bên.")
    elif not supported:
        st.warning("Máy chủ chưa có mô hình hỗ trợ RGB + MS + HS. Kiểm tra cấu hình checkpoint.")
    if health.get("warnings"):
        st.info("Chế độ hiện tại: " + health.get("active_model", "Chờ mô hình") + ". Xem trạng thái và checkpoint tại Mô hình & thực nghiệm.")
    settings = st.session_state.analysis_settings
    settings["mode"] = mode
    inputs_col, result_col = st.columns([5, 7], gap="large")
    bundle, errors = None, []
    with inputs_col, st.container(border=True, key="analysis_left"):
        section_heading("01", "Dữ liệu đầu vào")
        sources = ["Mẫu minh họa", "Tải tệp của bạn"] if health.get("mock_mode") else ["Tải tệp của bạn"]
        if settings.get("source") not in sources:
            settings["source"] = sources[0]
            if "source_selector" in st.session_state:
                st.session_state.source_selector = sources[0]
        if len(sources) > 1:
            source = st.segmented_control(
                "Nguồn dữ liệu", sources, default=settings.get("source", sources[0]),
                key="source_selector", width="stretch",
                disabled=pending,
                on_change=remember_setting, args=("source", "source_selector"),
            ) or settings.get("source", sources[0])
        else:
            source = sources[0]
        if source == "Mẫu minh họa":
            sample = st.selectbox("Chọn mẫu ảnh", list(SAMPLE_LABELS),
                                  index=list(SAMPLE_LABELS).index(settings.get("sample", "health")),
                                  format_func=SAMPLE_LABELS.get, key="sample_selector", disabled=pending,
                                  on_change=remember_setting, args=("sample", "sample_selector"))
            bundle = sample_bundle(sample, mode)
            signature = f"sample:{sample}:{mode}:{st.session_state.input_epoch}"

        # Reserve this slot before upload/preview so the action remains near the controls.
        action_area = st.container(key="analysis_action")
        upload_states = {}
        if source == "Tải tệp của bạn":
            modalities = ["RGB", "MS", "HS"]
            st.caption("Chọn đủ ba tệp cùng tên gốc vào đúng ô RGB, MS và HS.")
            files, digest = [], sha256(mode.encode())
            for modality in modalities:
                key = f"upload_{modality}_{st.session_state.input_epoch}"
                with st.container(key=f"uploader_{modality}"):
                    uploaded = st.file_uploader(
                        f"Ảnh {modality}" if modality == "RGB" else f"Dữ liệu {'đa phổ' if modality == 'MS' else 'siêu phổ'} ({modality})",
                        type=["png", "jpg", "jpeg"] if modality == "RGB" else ["npy", "tif", "tiff"],
                        help=f"PNG/JPG/JPEG, tối đa {health.get('max_image_size_mb', 10)} MB." if modality == "RGB" else f"NPY/TIFF, tối đa {health.get('max_spectral_size_mb', 50)} MB. Cần {'5' if modality == 'MS' else '125'} kênh.",
                        key=key, on_change=remember_upload, args=(modality, key), disabled=pending,
                    )
                file = st.session_state.stored_uploads.get(modality)
                if file is not None:
                    digest.update(file.modality.encode() + file.name.encode() + file.data)
                    if uploaded is None:
                        st.caption(f"Đang giữ: {file.name}. Chọn Bắt đầu lượt mới để bỏ tệp.")
                    try:
                        limit_mb = health.get("max_image_size_mb", 10) if modality == "RGB" else health.get("max_spectral_size_mb", 50)
                        if len(file.data) > limit_mb * 1024 * 1024:
                            raise InputError(f"Tệp vượt giới hạn API {limit_mb} MB.")
                        files.append(decode(file))
                        upload_states[modality] = "ready"
                    except InputError as exc:
                        upload_states[modality] = "error"
                        errors.append(f"{modality}: {exc}")
                else:
                    upload_states[modality] = "missing"
                    digest.update(f"missing:{modality}".encode())
            if len(files) == len(modalities) and not errors:
                try:
                    bundle = validate_bundle(mode, files)
                except InputError as exc:
                    errors.append(str(exc))
            signature = "upload:" + digest.hexdigest()

        signature += f":{api_url()}:{health.get('active_model')}:{health.get('mock_mode')}:{supported}"
        if signature != st.session_state.input_signature:
            st.session_state.current_result = None
            st.session_state.analysis_error = None
            st.session_state.input_signature = signature
        if pending and (bundle is None or not supported):
            pending = st.session_state.analysis_pending = False
        for message in errors:
            st.error(message, icon=":material/error_outline:")
        with action_area:
            if source == "Tải tệp của bạn":
                steps_html = "".join(
                    f'<span class="upload-step upload-step-{upload_states.get(m, "missing")}">'
                    f'<span class="upload-step-dot" aria-hidden="true">'
                    f'{"✓" if upload_states.get(m) == "ready" else ("!" if upload_states.get(m) == "error" else "○")}</span>'
                    f'{m}</span>'
                    for m in ("RGB", "MS", "HS")
                )
                st.html(f'<div class="upload-checklist" aria-label="Tiến độ tải tệp đầu vào">{steps_html}</div>')
            if not supported:
                label = "Chờ máy chủ sẵn sàng"
            elif bundle is not None:
                label = "Phân tích mẫu" if source == "Mẫu minh họa" else "Phân tích ảnh"
            elif source == "Tải tệp của bạn":
                ready_count = sum(state == "ready" for state in upload_states.values())
                missing = [m for m in ("RGB", "MS", "HS") if upload_states.get(m) != "ready"]
                if ready_count == 0 and not errors:
                    label = "Tải dữ liệu để bắt đầu"
                elif missing:
                    label = f"Còn thiếu {', '.join(missing)} ({ready_count}/3)"
                else:
                    label = "Kiểm tra lại dữ liệu đầu vào"
            else:
                label = "Tải dữ liệu để bắt đầu"
            st.button("Đang phân tích…" if pending else label, icon=":material/arrow_forward:",
                      type="primary", width="stretch", disabled=pending or bundle is None or not supported,
                      key="analyze_button", on_click=queue_analysis)
            error_slot = st.empty()
            if st.session_state.analysis_error:
                error_slot.error(st.session_state.analysis_error, icon=":material/error_outline:")
        if bundle:
            show_preview(bundle, disabled=pending)
        st.button("Bắt đầu lượt mới", icon=":material/restart_alt:", type="tertiary",
                  on_click=reset_analysis, key="reset_analysis", disabled=pending)
        if source == "Mẫu minh họa":
            with st.expander("Tải bộ mẫu và xem nguồn"):
                st.download_button("Tải bộ mẫu RGB + MS + HS", sample_zip(sample), f"agrivision_demo_{sample}.zip",
                                   "application/zip", icon=":material/download:", width="stretch", on_click="ignore")
                st.caption("Ảnh PlantVillage: CC BY-SA 3.0, Mohanty, Hughes & Salathé. Ảnh gốc không chỉnh sửa; MS/HS không phải phép đo đi kèm ảnh.")

    with result_col:
        with st.container(border=True, key="analysis_right"):
            section_heading("02", "Kết quả phân tích")
            # Clear the previous result before a slow request, including its exports.
            result_slot = st.empty()
            with result_slot.container():
                result = st.session_state.current_result
                if pending:
                    processing_panel(bundle)
                elif result:
                    render_result(result)
                    st.download_button("Xuất kết quả JSON", result_json(result), f"agrivision_{result.id}.json",
                                       "application/json", icon=":material/download:", on_click="ignore")
                    st.page_link("views/history.py", label="Xem trong lịch sử phân tích", icon=":material/arrow_forward:")
                else:
                    result_placeholder()

    # Paint the complete waiting panel before the synchronous HTTP request.
    # The next run replaces it with the result or a recoverable error.
    if pending:
        try:
            run_analysis(bundle)
        finally:
            st.session_state.analysis_pending = False
        st.rerun()


with st.container(key="page_content"):
    render()
