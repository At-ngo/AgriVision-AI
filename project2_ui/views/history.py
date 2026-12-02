from datetime import datetime

import streamlit as st

from components import empty_state, metric_strip, page_header, render_result, section_heading
from core.config import CLASSES, CLASS_LABELS, HISTORY_LIMIT
from core.service import history_csv, history_frame, result_json


def remove_result(result_id):
    st.session_state.history = [r for r in st.session_state.history if r.id != result_id]
    st.session_state.previews.pop(result_id, None)
    if st.session_state.current_result is not None and st.session_state.current_result.id == result_id:
        st.session_state.current_result = None


@st.dialog("Xóa toàn bộ lịch sử?")
def confirm_clear():
    st.write("Thao tác này xóa các lượt phân tích và ảnh xem trước trong phiên hiện tại.")
    left, right = st.columns(2)
    if left.button("Giữ lại", width="stretch"):
        st.rerun()
    if right.button("Xác nhận xóa", type="primary", width="stretch", key="confirm_delete_history"):
        st.session_state.history = []
        st.session_state.previews = {}
        st.session_state.current_result = None
        st.rerun()


def render():
    page_header("Lịch sử", "Lịch sử phân tích", "Tra cứu, so sánh và xuất kết quả trong phiên làm việc hiện tại.")
    history = st.session_state.history
    metric_strip([("Tổng lượt phân tích", f"{len(history):02}", f"Tối đa {HISTORY_LIMIT} lượt gần nhất"),
                  ("Suy luận thật", f"{sum(not r.is_demo for r in history):02}", "Kết quả từ mô hình"),
                  ("Lượt kiểm thử", f"{sum(r.is_demo for r in history):02}", "Giả lập hoặc dữ liệu minh họa")])
    st.caption("Lịch sử nằm trong bộ nhớ phiên. Tải CSV trước khi đóng hoặc tải lại tab trình duyệt nếu muốn giữ kết quả.")
    if not history:
        with st.container(border=True, key="history_empty"):
            empty_state("Chưa có lượt phân tích", "Tải dữ liệu ở trang phân tích ảnh. Kết quả từ máy chủ sẽ xuất hiện tại đây.", "history")
            st.page_link("views/analysis.py", label="Đi đến phân tích ảnh", icon=":material/arrow_forward:")
        return

    with st.container(border=True, key="history_controls"):
        section_heading("01", "Tra cứu kết quả", "Bộ lọc áp dụng cho cả danh sách và tệp CSV xuất ra.")
        a, b = st.columns([2, 1])
        query = a.text_input("Tìm tên tệp", placeholder="Nhập tên ảnh RGB…")
        label = b.selectbox("Lớp phân loại", ["all", *CLASSES], format_func=lambda v: "Tất cả lớp" if v == "all" else f"{CLASS_LABELS[v]} ({v})")
        filtered = [r for r in history if query.casefold() in r.inputs[0]["name"].casefold()
                    and (label == "all" or r.predicted_class == label)]
        st.caption(f"{len(filtered)} / {len(history)} lượt · {sum(r.is_demo for r in filtered)} lượt dùng giả lập hoặc dữ liệu minh họa.")
        display_frame = history_frame(filtered).drop(columns="Lớp").rename(columns={"Diễn giải": "Phân loại"})
        st.dataframe(display_frame, hide_index=True, width="stretch",
                     column_config={"Độ tin cậy (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                                    "P(Health)": None, "P(Rust)": None, "P(Other)": None})
        export_col, delete_col = st.columns([1, 1])
        export_col.download_button("Xuất danh sách CSV", history_csv(filtered), "agrivision_history.csv", "text/csv", icon=":material/download:", width="stretch", disabled=not filtered, on_click="ignore")
        if delete_col.button("Xóa toàn bộ lịch sử", icon=":material/delete_sweep:", width="stretch", key="clear_history"):
            confirm_clear()

    if not filtered:
        st.info("Không có kết quả phù hợp. Hãy đổi bộ lọc hoặc tên tệp tìm kiếm.")
        return
    with st.container(border=True, key="history_detail"):
        section_heading("02", "Chi tiết lượt phân tích", "Chọn một lượt từ danh sách lọc để xem ảnh, xác suất và tải JSON.")
        selected_id = st.selectbox("Chọn lượt để xem chi tiết", [r.id for r in filtered],
                                   format_func=lambda rid: next(f"{datetime.fromisoformat(r.created_at):%d/%m %H:%M:%S} · {r.inputs[0]['name']} · {CLASS_LABELS[r.predicted_class]} · {r.id}" for r in filtered if r.id == rid))
        selected = next(r for r in filtered if r.id == selected_id)
        left, right = st.columns([1, 1.15], gap="large")
        with left:
            preview = st.session_state.previews.get(selected.id)
            if preview:
                st.image(preview, width="stretch")
                st.caption(selected.inputs[0]["name"])
            st.caption("Nguồn: " + ("Mẫu minh họa" if selected.origin.startswith("sample:") else "Tệp người dùng tải lên"))
            st.download_button("Tải JSON lượt này", result_json(selected), f"agrivision_{selected.id}.json", "application/json", icon=":material/download:", width="stretch", on_click="ignore")
            st.button("Xóa lượt này", icon=":material/delete_outline:", width="stretch", on_click=remove_result, args=(selected.id,), key="delete_history_item")
        with right:
            render_result(selected, key="history_result", show_inputs=True, show_photo=False)


with st.container(key="page_content"):
    render()
