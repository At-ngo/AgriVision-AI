from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import PLOT_CONFIG, empty_state, metric_strip, page_header, plot_layout, section_heading
from core.config import CLASSES, CLASS_LABELS
from core.data import InputError
from core.experiments import artifacts_zip, demo_artifacts, read_confusion, read_history, read_report, read_predictions, report_archive
from core.api import ApiClient, ApiError
from experiment_details import live_summary, knowledge, comparison


def remember_artifact(name, key):
    uploaded = st.session_state[key]
    if uploaded is None:
        st.session_state.experiment_uploads.pop(name, None)
    else:
        st.session_state.experiment_uploads[name] = (uploaded.name, uploaded.getvalue())


def remember_source():
    st.session_state.experiment_source_saved = st.session_state.experiment_source


def read_artifact(name, parser, source, artifacts=None):
    if source == "demo":
        data = demo_artifacts()[name]
        st.markdown('<div class="source-label">Số liệu minh họa, chưa phải kết quả huấn luyện của đồ án.</div>', unsafe_allow_html=True)
    else:
        store = (st.session_state.server_artifacts if source == "server" else st.session_state.experiment_uploads) if artifacts is None else artifacts
        artifact = store.get(name)
        if artifact is None:
            empty_state("Chưa có báo cáo này", "Chọn lần kiểm định có tệp tương ứng từ AI Core." if source == "server" else f"Tải lên {name} ở phía trên để xem biểu đồ tương ứng.")
            return None
        filename, data = artifact
        label = "AI Core" if source == "server" else "Tệp tải lên"
        st.markdown(f'<div class="source-label source-real">{label}: {escape(filename)}</div>', unsafe_allow_html=True)
    try:
        return parser(data)
    except InputError as exc:
        st.error(str(exc), icon=":material/error_outline:")
        return None


def render_history(source, artifacts=None, checkpoint_epoch=None):
    frame = read_artifact("training_history.csv", read_history, source, artifacts)
    if frame is None:
        return
    best = frame.loc[frame.val_acc.idxmax()]
    metric_strip([("Epoch được lưu", len(frame), f"Từ {int(frame.epoch.min())} đến {int(frame.epoch.max())}"),
                  ("Độ chính xác tốt nhất", f"{best.val_acc:.1%}", f"Tập kiểm định · epoch {int(best.epoch)}"),
                  ("Loss thấp nhất", f"{frame.val_loss.min():.4f}", "Trên tập kiểm định")])
    left, right = st.columns(2, gap="large")
    for column, keys, title in ((left, ("train_acc", "val_acc"), "Accuracy theo epoch"),
                                (right, ("train_loss", "val_loss"), "Loss theo epoch")):
        with column:
            st.markdown(f"**{title}**")
            fig = go.Figure()
            for key, label, color in zip(keys, ("Huấn luyện", "Kiểm định"), ("#8ec9a7", "#cfad73")):
                fig.add_trace(go.Scatter(x=frame.epoch, y=frame[key], name=label, mode="lines+markers",
                                         line=dict(color=color, width=2.5), marker=dict(size=4),
                                         hovertemplate="Epoch %{x}<br>%{y:.4f}<extra>%{fullData.name}</extra>"))
            plot_layout(fig, 300)
            if checkpoint_epoch is not None:
                fig.add_vline(x=checkpoint_epoch, line_dash='dot', line_color='#cfad73', annotation_text='Checkpoint lưu')
            fig.update_xaxes(title="Epoch", dtick=max(1, len(frame) // 5))
            if keys[0].endswith("acc"):
                fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
            else:
                fig.update_yaxes(rangemode="tozero")
            st.plotly_chart(fig, config=PLOT_CONFIG, width="stretch", key=keys[0] + "_chart")
    with st.expander("Xem bảng lịch sử huấn luyện"):
        st.dataframe(frame, hide_index=True, width="stretch")
    if 'lr' in frame:
        st.caption('LR trong CSV là learning rate của nhóm tham số đầu tiên (backbone RGB), không phải LR của tất cả các head.')
        st.markdown("**Learning rate theo epoch**")
        lr_fig = go.Figure(go.Scatter(
            x=frame.epoch, y=frame['lr'], name="LR backbone RGB", mode="lines+markers",
            line=dict(color="#cfad73", width=2), marker=dict(size=4),
            hovertemplate="Epoch %{x}<br>LR %{y:.2e}<extra></extra>",
        ))
        plot_layout(lr_fig, 210)
        if checkpoint_epoch is not None:
            lr_fig.add_vline(x=checkpoint_epoch, line_dash='dot', line_color='#8ec9a7', annotation_text='Checkpoint lưu')
        lr_fig.update_xaxes(title="Epoch", dtick=max(1, len(frame) // 5))
        lr_fig.update_yaxes(title="Learning rate", tickformat=".1e", rangemode="tozero")
        st.plotly_chart(lr_fig, config=PLOT_CONFIG, width="stretch", key="lr_chart")


def render_report(source):
    value = read_artifact("final_val_classification_report.json", read_report, source)
    if value is None:
        return
    frame, accuracy = value
    classes = frame[frame["Lớp"].isin(CLASSES)]
    macro = frame[frame["Lớp"] == "macro avg"]
    macro_f1 = float(macro.iloc[0]["f1-score"]) if not macro.empty else float(classes["f1-score"].mean())
    metric_strip([("Độ chính xác (Accuracy)", "—" if accuracy is None else f"{accuracy:.2%}", "Theo báo cáo đã chọn"),
                  ("F1 trung bình", f"{macro_f1:.2%}", "Trung bình của ba lớp"),
                  ("Tổng số mẫu", int(classes.support.sum()), "Theo báo cáo từng lớp")])
    display_frame = frame.copy()
    display_frame["Lớp"] = display_frame["Lớp"].map(lambda name: f"{CLASS_LABELS[name]} ({name})" if name in CLASS_LABELS else {"macro avg": "Trung bình các lớp", "weighted avg": "Trung bình có trọng số"}.get(name, name))
    st.dataframe(display_frame, hide_index=True, width="stretch", column_config={
        "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
        "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
        "f1-score": st.column_config.NumberColumn("F1-score", format="%.4f"),
        "support": st.column_config.NumberColumn("Số mẫu", format="%d"),
    })
    st.caption("Precision: độ chính xác trong các mẫu được dự đoán thuộc lớp. Recall: tỷ lệ nhận ra các mẫu thực sự thuộc lớp. F1 cân bằng precision và recall.")


def render_confusion(source):
    frame = read_artifact("final_val_confusion_matrix.csv", read_confusion, source)
    if frame is None:
        return
    normalize = st.toggle("Hiển thị tỷ lệ theo nhãn thực tế", value=False)
    counts = frame.to_numpy()
    rows = counts.sum(axis=1, keepdims=True)
    values = counts / rows.clip(min=1) if normalize else counts
    fig = go.Figure(go.Heatmap(
        z=values, x=list(CLASSES), y=list(CLASSES),
        texttemplate="%{z:.1%}" if normalize else "%{z:.0f}",
        textfont=dict(size=17, color="#f2eee4"), colorscale=[[0, "#17291f"], [.5, "#3f6b50"], [1, "#8c6a3b"]],
        showscale=True, xgap=5, ygap=5,
        hovertemplate="Thực tế: %{y}<br>Dự đoán: %{x}<br>" + ("Tỷ lệ: %{z:.1%}" if normalize else "Số mẫu: %{z}") + "<extra></extra>",
    ))
    plot_layout(fig, 380)
    ticks = [f"{CLASS_LABELS[name]}<br>({name})" for name in CLASSES]
    fig.update_xaxes(title="Nhãn dự đoán", side="bottom", tickvals=list(CLASSES), ticktext=ticks)
    fig.update_yaxes(title="Nhãn thực tế", autorange="reversed", tickvals=list(CLASSES), ticktext=ticks)
    st.plotly_chart(fig, config=PLOT_CONFIG, width="stretch", key="confusion_chart")
    st.caption("Đường chéo là dự đoán đúng. Mỗi hàng biểu diễn nhãn thực tế; mỗi cột là nhãn dự đoán. Hàng không có mẫu hiển thị tỷ lệ 0%.")
    st.caption(' · '.join(f'{CLASS_LABELS[name]}: đúng {int(counts[i, i])}/{int(counts[i].sum())}' for i, name in enumerate(CLASSES)))
    errors = counts.copy()
    for i in range(len(CLASSES)):
        errors[i, i] = 0
    if errors.max() > 0:
        i, j = divmod(int(errors.argmax()), len(CLASSES))
        st.caption(f'Nhầm lẫn nhiều nhất: thực tế {CLASS_LABELS[CLASSES[i]]} → dự đoán {CLASS_LABELS[CLASSES[j]]}, {int(errors[i, j])} mẫu.')
    with st.expander("Xem số đếm gốc"):
        st.dataframe(frame, width="stretch")


def render_predictions(source):
    if source != 'server' or 'validation_predictions.csv' not in st.session_state.server_artifacts:
        empty_state('Chưa có bảng đối chiếu từng mẫu', 'Chọn một lần kiểm định đã xuất validation_predictions.csv từ project3_model.')
        return
    frame = read_artifact('validation_predictions.csv', read_predictions, source)
    if frame is None:
        return
    filter_left, filter_right = st.columns([1, 1], gap="medium", vertical_alignment="bottom")
    only_errors = filter_left.checkbox('Chỉ xem các mẫu dự đoán sai', value=True, key='prediction_errors_only')
    actual = filter_right.selectbox('Nhãn thực tế', ['all', *CLASSES], format_func=lambda name: 'Tất cả nhãn' if name == 'all' else CLASS_LABELS[name])
    selected = frame.loc[~frame.correct] if only_errors else frame
    if actual != 'all':
        selected = selected[selected.actual == actual]
    st.caption(f'{len(selected)} / {len(frame)} mẫu đang hiển thị · Tổng dự đoán sai: {int((~frame.correct).sum())}. Nhãn thực tế lấy từ tên mẫu trong validation.')
    st.dataframe(selected.rename(columns={'Id': 'Tên mẫu', 'actual': 'Thực tế', 'prediction': 'Dự đoán', 'confidence': 'Độ tin cậy', 'correct': 'Đúng'}),
                 hide_index=True, width='stretch', column_config={'Độ tin cậy': st.column_config.NumberColumn(format='percent'),
                 **{name: st.column_config.NumberColumn(format='percent') for name in CLASSES}})
    st.download_button('Tải bảng đối chiếu CSV', frame.drop(columns='correct').to_csv(index=False).encode('utf-8-sig'),
                       'validation_predictions.csv', 'text/csv', on_click='ignore')


def render():
    page_header('Mô hình', 'Mô hình và thực nghiệm', 'Kiến trúc thực tế, dữ liệu đã chia và kết quả kiểm định từ cặp checkpoint đang triển khai.')
    catalog = {}
    try:
        catalog = ApiClient().experiments()
    except ApiError as exc:
        st.error(str(exc))
    project = live_summary(catalog)
    knowledge(project, catalog.get('runtime', {}))
    has_comparison = bool(project.get('comparison'))
    if has_comparison:
        with st.container(border=True, key='model_comparison'):
            comparison(project)

    with st.container(border=True, key='experiment_chart'):
        section_heading('03' if has_comparison else '02', 'Báo cáo và đối chiếu validation', 'Báo cáo từng lớp, ma trận nhầm lẫn, dự đoán từng mẫu và lịch sử SS-CFNet.')
        sources = {'server': 'AI Core qua API', 'upload': 'Tệp thực nghiệm của bạn', 'demo': 'Số liệu minh họa'}
        source = st.radio('Nguồn số liệu', list(sources), format_func=sources.get,
                          index=list(sources).index(st.session_state.experiment_source_saved),
                          horizontal=True, key='experiment_source', on_change=remember_source)
        runs = catalog.get('runs', [])
        st.session_state.server_artifacts = {}
        if source == 'server':
            if runs:
                default = next((i for i, run in enumerate(runs) if '/hybrid_v6_validation|' in run['id']), 0)
                run_id = st.selectbox('Lần chạy thực nghiệm', [run['id'] for run in runs], index=default,
                                     format_func=lambda value: next(run['label'] for run in runs if run['id'] == value))
                selected = next(run for run in runs if run['id'] == run_id)
                scope = selected.get('metadata', {})
                if scope:
                    st.caption(f"Phạm vi: {'toàn bộ validation' if scope.get('scope') == 'validation_all' else 'validation có HS khác 0'} · {scope.get('samples', '—')} mẫu · Cùng checkpoint và manifest ghi trong hồ sơ kiểm định.")
                try:
                    for name, path in selected['artifacts'].items():
                        st.session_state.server_artifacts[name] = (path, ApiClient().artifact(run_id, name))
                except ApiError as exc:
                    st.error(str(exc))
                if st.session_state.server_artifacts:
                    st.download_button('Tải bộ báo cáo đã chọn', report_archive(st.session_state.server_artifacts),
                                       'agrivision_validation_reports.zip', 'application/zip', icon=':material/download:', on_click='ignore')
            else:
                st.info('Chưa có báo cáo từ AI Core. Xuất báo cáo bằng export_experiment_report.py sau khi đã có đủ checkpoint và dataset.')
        elif source == 'upload':
            st.caption('Nhập báo cáo khác để đối chiếu, tối đa 5 MB/tệp. Các chỉ số của tệp này độc lập với hồ sơ checkpoint đang phục vụ ở phía trên.')
            for column, name, label, extension in zip(st.columns(3),
                ('training_history.csv', 'final_val_classification_report.json', 'final_val_confusion_matrix.csv'),
                ('Lịch sử huấn luyện', 'Báo cáo phân loại', 'Ma trận nhầm lẫn'), ('csv', 'json', 'csv')):
                with column:
                    key = 'artifact_' + name
                    value = st.file_uploader(label, type=[extension], key=key, on_change=remember_artifact, args=(name, key))
                    if value is None and name in st.session_state.experiment_uploads:
                        st.caption('Đang giữ: ' + st.session_state.experiment_uploads[name][0])
        else:
            st.warning('Đang xem dữ liệu tổng hợp để thử biểu đồ. Đây không phải kết quả thực nghiệm của dự án.')
            with st.expander('Bộ báo cáo minh họa'):
                st.download_button('Tải bộ báo cáo mẫu để thử nhập', artifacts_zip(), 'agrivision_demo_reports.zip', 'application/zip', on_click='ignore')

        report_tab, confusion_tab, samples_tab, train_tab = st.tabs(['Đánh giá theo lớp', 'Ma trận nhầm lẫn', 'Đối chiếu từng mẫu', 'Huấn luyện SS-CFNet'])
        with report_tab:
            render_report(source)
        with confusion_tab:
            render_confusion(source)
        with samples_tab:
            render_predictions(source)
        with train_tab:
            if source == 'server':
                training_runs = [run for run in runs if 'training_history.csv' in run['artifacts']]
                if training_runs:
                    training_id = st.selectbox('Nhật ký SS-CFNet độc lập với báo cáo kiểm định ở trên', [run['id'] for run in training_runs],
                                              format_func=lambda value: next(run['label'] for run in training_runs if run['id'] == value))
                    training = next(run for run in training_runs if run['id'] == training_id)
                    path = training['artifacts']['training_history.csv']
                    try:
                        content = ApiClient().artifact(training_id, 'training_history.csv')
                        st.caption('Lịch sử lấy từ checkpoint SS-CFNet, không phải quá trình fit SVM/LR hoặc lịch sử của phép ensemble.')
                        render_history(source, {'training_history.csv': (path, content)}, project.get('dl_checkpoint', {}).get('epoch'))
                    except ApiError as exc:
                        st.error(str(exc))
                else:
                    empty_state('Chưa có nhật ký huấn luyện', 'Chưa tìm thấy training_history.csv từ checkpoint SS-CFNet. Không gắn lịch sử giả vào báo cáo Hybrid.')
            else:
                render_history(source)

    with st.expander('Về đồ án AgriVision-AI', icon=':material/school:'):
        st.markdown('**Nền tảng thị giác máy tính trong phân loại ảnh nông nghiệp**  \nĐồ án môn **Phân tích và nhận dạng mẫu · 2026**, Trường Đại học Sài Gòn.  \nGiảng viên: **Nguyễn Thanh Phước**.')
        st.dataframe(pd.DataFrame({'Thành viên': ['Ngô Đông Ất', 'Nguyễn Đăng Khoa', 'Lê Thanh Phát'],
                                   'Mã sinh viên': ['3123410014', '3123410169', '3123410258']}), hide_index=True, width='stretch')
        st.caption('project3_model huấn luyện, kiểm định và xuất artifact → project1_api nạp checkpoint, phục vụ suy luận và báo cáo → project2_ui hiển thị, đối chiếu và xuất kết quả.')


with st.container(key='page_content'):
    render()
