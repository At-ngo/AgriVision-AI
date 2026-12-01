"""Shared presentation components. Escape user content before HTML rendering."""

from html import escape
from base64 import b64encode
from functools import lru_cache
from pathlib import Path
from math import exp, sin
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from core.config import CLASSES, CLASS_COLORS, CLASS_LABELS, HEADING_FONT, UI_FONT
from core.api import ApiClient, ApiError, api_url

ROOT = Path(__file__).parent
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}
LEAF = '<svg viewBox="0 0 32 32" fill="none" aria-hidden="true"><path d="M25 6C12 3 5 10 7 19c2 9 18 10 18-13Z" stroke="currentColor" stroke-width="1.8"/><path d="M6 27 22 10M13 20l-1-7m6 2 6 1" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>'


def init_state():
    defaults = {"history": [], "previews": {}, "current_result": None,
                "input_signature": None, "input_epoch": 0, "analysis_settings": {},
                "stored_uploads": {}, "decoded_cache": {}, "experiment_uploads": {},
                "experiment_source_saved": "server", "server_artifacts": {}, "backend": {},
                "analysis_pending": False, "analysis_error": None}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@lru_cache(maxsize=1)
def bundled_fonts():
    faces = (("Be Vietnam Pro", "BeVietnamPro-Regular.ttf", "400", "normal"),
             ("Be Vietnam Pro", "BeVietnamPro-Medium.ttf", "500", "normal"),
             ("Be Vietnam Pro", "BeVietnamPro-SemiBold.ttf", "600", "normal"),
             ("Fraunces", "Fraunces[SOFT,WONK,opsz,wght].ttf", "100 900", "normal"),
             ("Fraunces", "Fraunces-Italic[SOFT,WONK,opsz,wght].ttf", "100 900", "italic"))
    rules = []
    for family, name, weight, style in faces:
        path = ROOT / "assets" / "fonts" / name
        if path.exists():
            data = b64encode(path.read_bytes()).decode("ascii")
            rules.append(f'@font-face{{font-family:"{family}";font-style:{style};font-weight:{weight};font-display:swap;src:url("data:font/ttf;base64,{data}") format("truetype");}}')
    return "".join(rules)


def load_style():
    style = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    st.html("<style>" + bundled_fonts() + ":root{--ag-font:" + UI_FONT + ";--ag-heading-font:" + HEADING_FONT + ";}" + style + "</style>")


@st.dialog("Hướng dẫn nhanh")
def quick_help():
    st.markdown("1. Tải đủ ba tệp **RGB + MS + HS** của cùng một mẫu.\n2. Kiểm tra ảnh và các kênh phổ xem trước.\n3. Nhấn **Phân tích ảnh**, xem kết quả và tải JSON.\n4. Mở **Lịch sử phân tích** để tìm kiếm hoặc xuất CSV.")
    st.markdown("**MS** là ảnh đa phổ (5 kênh); **HS** là ảnh siêu phổ (125 kênh). Ba tệp của chế độ kết hợp cần cùng tên gốc.")
    st.caption("Giao diện dùng mô hình đa phương thức, cần đủ RGB, MS và HS. Mẫu minh họa chỉ xuất hiện khi API được cấu hình MOCK_MODE=true. Khi mất kết nối, hãy nhấn Kết nối lại ở thanh bên.")


@st.cache_data(ttl=10, show_spinner=False)
def backend_status(url):
    try:
        return {"available": True, **ApiClient(url).status()}
    except ApiError as exc:
        return {"available": False, "error": str(exc), "health": {}, "classes": []}


def sidebar(pages, active_page):
    with st.sidebar:
        st.markdown(f'<div class="brand"><span class="brand-icon">{LEAF}</span><div>AgriVision<span>Nông nghiệp thông minh</span></div></div>', unsafe_allow_html=True)
        # st.markdown('<div class="nav-eyebrow">KHÔNG GIAN LÀM VIỆC</div>', unsafe_allow_html=True)
        for index, page in enumerate(pages):
            key = "nav_active" if page.url_path == active_page.url_path else f"nav_{index}"
            with st.container(key=key):
                st.page_link(page, label=page.title, icon=page.icon)
        st.button("Hướng dẫn nhanh", icon=":material/help_outline:", type="tertiary", on_click=quick_help, key="quick_help")
        backend = backend_status(api_url())
        st.session_state.backend = backend
        health = backend["health"]
        with st.container(border=True, key="connection_card"):
            if not backend["available"]:
                st.markdown("**Chưa kết nối máy chủ**")
                st.caption(backend["error"])
            elif "multimodal" not in health.get("supported_modes", []):
                st.markdown("**Máy chủ chờ mô hình**")
                st.caption("Cần mô hình nhận đủ RGB, MS và HS. Kiểm tra checkpoint rồi khởi động lại API.")
            else:
                st.markdown("**Đã kết nối · " + ("Giả lập API" if health["mock_mode"] else "Mô hình thật") + "**")
                st.caption(health["active_model"])
                st.caption("Đầu vào: RGB + MS + HS")
            if st.button("Kết nối lại", icon=":material/refresh:", width="stretch", key="reconnect_api"):
                backend_status.clear()
                st.rerun()
        st.markdown('<div class="sidebar-footer"><span>Đồ án nhận dạng mẫu · 2026</span><strong>Trường Đại học Sài Gòn</strong></div>', unsafe_allow_html=True)


def page_header(section, title, subtitle):
    if section == "Phân tích ảnh":
        curves = []
        # Decorative 125-point signatures, never presented as a measured sample.
        for offset, opacity in ((0, 1), (22, .38), (-19, .22)):
            points = []
            for band in range(125):
                x = 20 + band * 3.2
                y = 153 - 86 / (1 + exp(-(band - 57) / 6)) + 14 * sin(band / 10) + offset
                points.append(f"{x:.1f},{y:.1f}")
            curves.append(f'<polyline class="spectral-curve" points="{" ".join(points)}" opacity="{opacity}" pathLength="1"/>')
        grid = ''.join(f'<path d="M20 {y}H418"/>' for y in (40, 80, 120, 160))
        svg_style = ".spectral-grid{stroke:#95a184;stroke-opacity:.13;stroke-width:1}text{font:8px sans-serif;fill:#a2ad98}.spectral-curve{stroke-dasharray:1;animation:draw 1.3s cubic-bezier(.2,.7,.2,1) both}@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}@media(prefers-reduced-motion:reduce){.spectral-curve{animation:none}}"
        spectrum_svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 205" fill="none"><style>{svg_style}</style><defs><linearGradient id="spectral-fade"><stop stop-color="#cfad73" stop-opacity=".15"/><stop offset=".45" stop-color="#cfad73"/><stop offset="1" stop-color="#cfad73" stop-opacity=".25"/></linearGradient></defs><g class="spectral-grid">{grid}<path d="M20 25V176H418"/></g><g stroke="url(#spectral-fade)" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">{"".join(curves)}</g><text x="20" y="197">01</text><text x="208" y="197">KÊNH PHỔ</text><text x="398" y="197">125</text></svg>'
        graphic = b64encode(spectrum_svg.encode("utf-8")).decode("ascii")
        st.html(f'<header class="spectral-hero"><div class="hero-copy"><div class="eyebrow"><span></span> AGRIVISION / PHÂN TÍCH ĐA PHƯƠNG THỨC</div><h1>Phân tích ảnh <em>nông nghiệp</em></h1><p>{escape(subtitle)}</p><div class="hero-modalities"><span>RGB <b>03</b></span><i></i><span>MS <b>05</b></span><i></i><span>HS <b>125</b></span><small>KÊNH DỮ LIỆU</small></div></div><div class="hero-spectrum" aria-hidden="true"><div class="spectrum-label">SPECTRAL SIGNATURE <span>125 BANDS</span></div><img class="spectrum-graphic" src="data:image/svg+xml;base64,{graphic}" alt=""/><span class="spectrum-note">Đường cong minh họa · không phải phổ đo của mẫu</span></div></header>')
    else:
        st.markdown(f'<div class="page-heading"><div class="eyebrow">AGRIVISION / {escape(section.upper())}</div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>', unsafe_allow_html=True)


def section_heading(number, title, caption=""):
    st.markdown(f'<div class="section-heading"><span class="section-number">{escape(number)}</span><div><h3>{escape(title)}</h3><p>{escape(caption)}</p></div></div>', unsafe_allow_html=True)


def metric_strip(items):
    cards = "".join(
        f'<div class="metric-card"><div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value">{escape(str(value))}</div>'
        f'<div class="metric-detail">{escape(detail)}</div></div>'
        for label, value, detail in items
    )
    st.markdown(f'<div class="metric-grid" style="--metric-count:{len(items)}">{cards}</div>', unsafe_allow_html=True)


def result_placeholder():
    rows = "".join(f'<div class="skeleton-row"><span>{escape(CLASS_LABELS[name])} <small>({name})</small></span><span class="skeleton-track" aria-hidden="true"></span><span class="skeleton-value" aria-hidden="true">—</span></div>' for name in CLASSES)
    st.markdown(f'<div class="result-placeholder"><div class="scan-emblem">{LEAF}<span>RGB + MS + HS</span></div><p class="placeholder-title">Sẵn sàng khám phá<br>những điều <em>mắt chưa thấy.</em></p><p>Thêm ba ảnh của cùng một mẫu.<br>Kết quả phân tích sẽ xuất hiện tại đây.</p><div class="skeleton-chart" aria-label="Khung xem trước kết quả, chưa có dự đoán">{rows}</div><div class="waiting-label"><span></span> CHỜ DỮ LIỆU ĐẦU VÀO</div></div>', unsafe_allow_html=True)


def processing_panel(bundle):
    """A waiting visualization, without inventing model progress or probabilities."""
    image = Image.fromarray(bundle.files[0].array)
    image.thumbnail((400, 400))
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=85)
    photo = b64encode(buffer.getvalue()).decode("ascii")

    hs = bundle.files[2].array
    spectrum = hs.astype(np.float64).mean(axis=(1, 2))
    span = float(np.ptp(spectrum))
    spectrum = (spectrum - spectrum.min()) / span if span else np.zeros_like(spectrum)
    points = " ".join(f"{12 + i * 216 / max(len(spectrum) - 1, 1):.2f},{94 - v * 65:.2f}"
                      for i, v in enumerate(spectrum))
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 120" fill="none">'
           '<style>.trace{stroke-dasharray:.22 .78;animation:trace 2.8s linear infinite}'
           '@keyframes trace{to{stroke-dashoffset:-1}}'
           '@media(prefers-reduced-motion:reduce){.trace{animation:none}}</style>'
           '<path d="M12 24H228M12 59H228M12 94H228" stroke="#30463b"/>'
           f'<polyline points="{points}" stroke="#8ec9a7" stroke-width="1.5" opacity=".55"/>'
           f'<polyline class="trace" points="{points}" pathLength="1" stroke="#e6c995" stroke-width="2"/>'
           '<g fill="#a4b5ab" font-family="sans-serif" font-size="9">'
           '<text x="12" y="114">01</text><text x="211" y="114">125</text></g></svg>')
    graphic = b64encode(svg.encode("utf-8")).decode("ascii")
    channels = ''.join(
        f'<div class="processing-channel" style="--channel-delay:{i * 500}ms">'
        f'<span>{name}</span><small>{count} kênh</small></div>'
        for i, (name, count) in enumerate((("RGB", 3), ("MS", 5), ("HS", hs.shape[0])))
    )
    st.html(
        '<div class="processing-backdrop" aria-hidden="true"></div>'
        '<div class="analysis-processing" role="status" aria-live="polite" aria-busy="true">'
        '<div class="processing-heading"><span class="processing-orbit" aria-hidden="true"></span>'
        '<span>ĐANG PHÂN TÍCH ĐA PHƯƠNG THỨC</span></div>'
        '<h3>Nhìn sâu hơn<br><em>từng kênh ảnh.</em></h3>'
        '<div class="processing-visuals" aria-hidden="true">'
        f'<div class="processing-scan"><img src="data:image/jpeg;base64,{photo}" alt=""/>'
        '<div class="scan-grid"></div><div class="scan-sweep"></div><span>RGB / MẪU ĐANG PHÂN TÍCH</span></div>'
        '<div class="processing-spectrum"><div class="chart-eyebrow">TÍN HIỆU SIÊU PHỔ</div>'
        f'<img src="data:image/svg+xml;base64,{graphic}" alt=""/>'
        '<p>Cường độ trung bình theo kênh<br>Chuẩn hóa tương đối để hiển thị</p></div></div>'
        f'<div class="processing-channels" aria-hidden="true">{channels}</div>'
        '<div class="processing-wait"><span class="processing-track" aria-hidden="true"><i></i></span>'
        '<p>Đang chờ kết quả từ mô hình<span>Vui lòng giữ trang này trong lúc phân tích.</span></p></div></div>'
    )


def empty_state(title, detail, icon="scan"):
    paths = {
        "scan": '<path d="M8 15V8h7m18 0h7v7M8 33v7h7m18 0h7v-7"/><path d="M30 17c-11-2-15 4-12 11s13 5 12-11Z"/><path d="m16 33 12-13"/>',
        "history": '<circle cx="24" cy="24" r="16"/><path d="M24 14v11l7 4M8 9v10h10"/>',
    }
    st.markdown(f'<div class="empty-state"><div class="empty-icon"><svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths[icon]}</svg></div><h3>{escape(title)}</h3><p>{escape(detail)}</p></div>', unsafe_allow_html=True)


def plot_layout(fig, height=280):
    fig.update_layout(
        height=height, margin=dict(l=12, r=12, t=18, b=22),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=UI_FONT, color="#b9c8c0", size=14),
        legend=dict(orientation="h", y=1.16, x=0, font=dict(size=13)),
        hoverlabel=dict(bgcolor="#1c3027", font=dict(family=UI_FONT, size=14, color="#f2eee4")),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#30463b", automargin=True)
    fig.update_yaxes(gridcolor="#263b30", zeroline=False, automargin=True)
    return fig


def probability_chart(result, key):
    rows = []
    for i, name in enumerate(CLASSES):
        value = float(result.probabilities[name]) * 100
        winner = " probability-winner" if name == result.predicted_class else ""
        rows.append(f'<div class="probability-row{winner}" style="--bar-color:{CLASS_COLORS[name]};--delay:{i * 70}ms"><div class="probability-label"><span>{escape(CLASS_LABELS[name])} <small>{name}</small></span><strong>{value:.1f}%</strong></div><div class="probability-track" role="meter" aria-label="Xác suất {escape(CLASS_LABELS[name])}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{value:.4f}"><span style="width:{value:.4f}%"></span></div></div>')
    st.html('<div class="probability-chart"><div class="chart-eyebrow">PHÂN BỐ XÁC SUẤT <span>03 LỚP</span></div>' + ''.join(rows) + '</div>')


def render_result(result, key="result", show_inputs=False):
    color = CLASS_COLORS[result.predicted_class]
    preview = st.session_state.get("previews", {}).get(result.id)
    photo = ''
    if preview:
        data = b64encode(preview).decode('ascii')
        photo = f'<figure class="result-photo"><img src="data:image/jpeg;base64,{data}" alt="Ảnh RGB gốc của mẫu được phân tích"/><figcaption>RGB / ẢNH GỐC</figcaption></figure>'
    st.html(f'<div class="prediction prediction-{result.predicted_class.lower()}" style="--prediction-color:{color}" role="status"><div class="prediction-row"><div class="prediction-copy"><div class="eyebrow">KẾT QUẢ NHẬN DẠNG</div><h2>{escape(CLASS_LABELS[result.predicted_class])}</h2><p class="prediction-class"><span></span>{escape(result.predicted_class)}</p><div class="confidence"><span class="confidence-number" style="--target:{result.confidence * 100:.1f}" data-value="{result.confidence * 100:.1f}" aria-hidden="true">{result.confidence * 100:.1f}%</span><span class="sr-only">{result.confidence:.1%}</span><span class="confidence-label">Độ tin cậy của dự đoán</span></div></div>{photo}</div></div>')
    probability_chart(result, key + "_chart")
    st.caption(f"{result.model} · {result.inference_time_ms:.1f} ms · Mã lượt {result.id}")
    if result.is_demo:
        st.markdown('<div class="demo-notice" role="note">Kết quả kiểm thử — API đang giả lập hoặc đầu vào là bộ mẫu minh họa.</div>', unsafe_allow_html=True)
    for warning in result.warnings or []:
        if show_inputs or warning not in st.session_state.get("backend", {}).get("health", {}).get("warnings", []):
            st.info(warning)
    if result.diagnosis and not result.is_demo:
        st.markdown("**Thông tin tham khảo**")
        st.write(result.diagnosis.get("recommendation", ""))
    if show_inputs:
        st.dataframe(pd.DataFrame(result.inputs).rename(columns={"name": "Tệp", "modality": "Loại", "channels": "Kênh", "width": "Rộng", "height": "Cao", "bytes": "Bytes"}), hide_index=True, width="stretch")


def footer():
    st.markdown('<div class="app-footer"><span>AgriVision-AI <span class="footer-dot">·</span> Phân tích và nhận dạng mẫu</span><span>SGU · 2026</span></div>', unsafe_allow_html=True)
