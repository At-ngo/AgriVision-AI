"""Project-specific model card, grounded in the API's exported evidence."""
from html import escape
import json

import pandas as pd
import streamlit as st

from components import metric_strip, section_heading
from core.config import CLASSES, CLASS_LABELS
from core.project_details import BRANCHES, CONFIG_LABELS, FEATURES, PREPROCESSING


def live_summary(catalog):
    project = catalog.get('project') or {}
    runtime = catalog.get('runtime') or st.session_state.backend.get('health', {})
    metrics = catalog.get('checkpoint_metrics', {})
    full = next((row for row in project.get('comparison', []) if row['id'] == 'hybrid_v6_validation'), {})
    accuracy, f1 = full.get('accuracy', metrics.get('val_acc')), full.get('macro_f1', metrics.get('val_f1'))
    metric_strip([
        ('Hybrid v6 · Accuracy', '—' if accuracy is None else f'{accuracy:.2%}', f"{full['correct']}/{full['samples']} mẫu đúng" if full else 'Metadata checkpoint'),
        ('Hybrid v6 · Macro F1', '—' if f1 is None else f'{f1:.2%}', 'Trung bình F1 của Health / Other / Rust'),
        ('Validation có nhãn', str(full.get('samples', '—')), 'Tách từ train; không phải val/ Kaggle'),
    ])
    with st.container(border=True, key='model_live'):
        st.markdown('**Đang phục vụ:** ' + runtime.get('active_model', 'Chưa kết nối API'))
        state = runtime.get('components', {})
        chips = ''.join(f'<span class="model-chip {"model-chip-ready" if ready else ""}">{name} · {"đã nạp" if ready else "chưa nạp"}</span>'
                        for name, ready in (('SS-CFNet', state.get('dl')), ('SVM', state.get('svm')), ('Logistic Regression', state.get('lr'))))
        if state:
            st.html('<div class="model-chips">' + chips + '</div>')
        st.caption(f"Thiết bị: {runtime.get('device', '—').upper()} · Đầu vào: RGB + MS + HS · Thứ tự lớp: Health=0, Other=1, Rust=2")
        if project.get('matches_active_checkpoint') and project.get('hybrid_metadata_reproduced'):
            st.success('Đã đối chiếu SHA-256 với hai checkpoint đang nạp và tái lập kết quả Hybrid trên validation.', icon=':material/verified:')
        elif project:
            st.warning('Báo cáo là một lần kiểm định đã lưu; cặp checkpoint đang phục vụ chưa khớp toàn bộ SHA-256 của báo cáo.')
        else:
            st.caption('Chưa có bản xuất kiểm định chi tiết. Các chỉ số phía trên, nếu có, lấy từ metadata checkpoint.')
        for warning in runtime.get('warnings', []):
            st.info(warning)
    return project


def knowledge(project, runtime):
    with st.container(border=True, key='architecture_card'):
        section_heading('01', 'Mô hình của dự án', 'SS-CFNet v5 là nhánh Deep Learning; Hybrid v6 phối hợp nhánh này với hai mô hình thống kê.')
        architecture, dataset, training, provenance = st.tabs(['Kiến trúc & đặc trưng', 'Dữ liệu & split', 'Huấn luyện & suy luận', 'Checkpoint & nguồn'])
        with architecture:
            weights = runtime.get('weights') or project.get('weights') or {'dl': .3, 'svm': .5, 'lr': .2}
            cards = ''.join(f'<div class="ensemble-node"><span>{weight:.0%}</span><strong>{name}</strong><small>{detail}</small></div>'
                            for name, weight, detail in (
                                ('SS-CFNet v5', weights['dl'], 'RGB + HS + MS · TTA 3 lượt'),
                                ('SVM-RBF', weights['svm'], '916 đặc trưng · StandardScaler'),
                                ('Logistic Regression', weights['lr'], '916 đặc trưng · StandardScaler')))
            st.html('<div class="ensemble-map">' + cards + '</div><div class="ensemble-output">Trộn xác suất → Health / Other / Rust</div>')
            st.latex(r'p_{Hybrid}=w_{DL}\,p_{DL,TTA}+w_{SVM}\,p_{SVM}+w_{LR}\,p_{LR}')
            st.markdown('**Bên trong SS-CFNet v5** — RGB cung cấp logits chính; hai nhánh phổ tạo phần hiệu chỉnh qua cổng residual học được.')
            st.dataframe(pd.DataFrame(BRANCHES, columns=['Nhánh', 'Tensor / số chiều', 'Đường xử lý', 'Chi tiết']), hide_index=True, width='stretch')
            st.latex(r'z_{DL}=z_{RGB}+\alpha\,z_{spectral},\qquad \alpha=\sigma(g([f_{RGB},f_{HS},f_{MS}]))')
            if project.get('parameter_counts'):
                st.caption(f"SS-CFNet có {project['total_parameters']:,} tham số, đếm trực tiếp từ kiến trúc đã nạp checkpoint.")
                with st.expander('Số tham số từng nhánh'):
                    st.dataframe(pd.DataFrame(project['parameter_counts'].items(), columns=['Module', 'Tham số']), hide_index=True, width='stretch')
            st.markdown('**916 đặc trưng cho SVM và Logistic Regression**')
            st.dataframe(pd.DataFrame(FEATURES, columns=['Nhóm đặc trưng', 'Số chiều', 'Cách tính']), hide_index=True, width='stretch')
            svm, lr = project.get('svm', {}), project.get('lr', {})
            if svm and lr:
                st.caption(f"SVM: kernel={svm['kernel']}, C={svm['C']}, probability=True, {svm['support_vectors']} support vectors. Logistic Regression: C={lr['C']}, max_iter={lr['max_iter']}. Mỗi pipeline có StandardScaler riêng.")
            st.info('HS toàn số 0: dùng 100% xác suất SS-CFNet, bỏ SVM/LR cho mẫu đó. SS-CFNet vẫn nhận RGB và MS; đây không phải một checkpoint RGB-only. Giao diện luôn yêu cầu đủ ba tệp.')
        with dataset:
            data = project.get('dataset', {})
            if data:
                rows = [{'Tập': {'train': 'Train', 'validation': 'Validation có nhãn', 'val': 'val/ Kaggle · submission'}[row['split']],
                         'Số mẫu': row['samples'], 'Có nhãn': 'Có' if row['has_labels'] else 'Không',
                         **{CLASS_LABELS[c]: row['class_counts'].get(c, '—') for c in CLASSES}}
                        for row in data['splits']]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
                st.markdown('**Một mẫu gồm ba tệp cùng tên gốc:** RGB `.png`, MS `.tif`, HS `.tif`. Nhãn lấy từ tiền tố Health/Other/Rust của tên tệp có nhãn.')
                st.caption('Split vật lý từ Drive được giữ nguyên bằng split_manifest.csv. 480 train / 120 validation tương ứng 80% / 20% của 600 mẫu có nhãn; không chia lại ngẫu nhiên khi mở giao diện.')
                zeros = data.get('zero_hs', {})
                counts = {split: len(names) for split, names in zeros.items()}
                st.info(f"HS toàn số 0: train {counts.get('train', 0)}, validation {counts.get('validation', 0)}, val/ {counts.get('val', 0)}. SVM/LR được fit trên {project['svm']['fit_samples']} mẫu train có HS khác 0; SS-CFNet dùng 480 mẫu train.")
                with st.expander('Kích thước tệp thực tế và các mẫu HS bằng 0'):
                    shapes = [{'Loại': modality, 'Shape nguồn': shape, 'Số tệp': n} for modality, shapes in data['shapes'].items() for shape, n in shapes.items()]
                    st.dataframe(pd.DataFrame(shapes), hide_index=True, width='stretch')
                    st.caption(f"Có {data['hs_126_channels']} tệp HS 126 kênh trong toàn bộ dữ liệu đã quét; bộ nạp giữ 125 kênh đầu.")
                    st.dataframe(pd.DataFrame([{'Tập': split, 'Tên mẫu': name} for split, names in zeros.items() for name in names]), hide_index=True, width='stretch')
                st.code('Data/seed42_val20/\n├── train/{RGB,MS,HS}          # 480 mẫu\n├── validation/{RGB,MS,HS}     # 120 mẫu có nhãn\n│   └── ground_truth.csv\n├── val/{RGB,MS,HS}            # 300 mẫu không nhãn\n└── split_manifest.csv', language='text')
                st.caption('ground_truth.csv nằm trực tiếp trong validation/. Các số lượng ở trên được kiểm tra từ dữ liệu khi xuất báo cáo.')
            else:
                st.info('Chưa có thống kê dữ liệu đã kiểm tra từ API. Không suy ra số mẫu từ biểu đồ minh họa.')
            st.markdown('[Bộ dữ liệu Kaggle](https://www.kaggle.com/competitions/beyond-visible-spectrum-ai-for-agriculture-2026/data) · [Split Drive do nhóm cung cấp](https://drive.google.com/drive/folders/1a7OE_OZG2wfGU7VjhK_AMqB5bcw0ReDe)')
            st.caption('val/ Kaggle không có ground truth cục bộ. Accuracy/F1 trong trang này tính trên validation nội bộ có nhãn, không phải điểm leaderboard Kaggle.')
        with training:
            profile = project.get('training_profile', {})
            if profile:
                st.markdown('**Cấu hình SS-CFNet:** `src/configs/experiments/sg_cfnet_multimodal.yaml`')
                st.caption('Bảng này mô tả cấu hình trong mã nguồn. Các chỉ số và epoch thực sự được lưu trong checkpoint được ghi riêng bên dưới.')
                st.dataframe(pd.DataFrame([{'Tham số': CONFIG_LABELS.get(key, key), 'Giá trị cấu hình': str(value)} for key, value in profile.items()]), hide_index=True, width='stretch')
            ckpt, history = project.get('dl_checkpoint', {}), project.get('history', {})
            if ckpt:
                st.info(f"Checkpoint được lưu ở epoch {ckpt['epoch']}, best_epoch={ckpt['best_epoch']}. Trong checkpoint có {history['rows']} epoch lịch sử ({history['first_epoch']}–{history['last_epoch']}); 100 là giới hạn cấu hình, không phải bằng chứng đã chạy đủ 100 epoch.")
                st.caption(f"Chỉ số lưu của SS-CFNet, không TTA: Accuracy {ckpt['best_val_acc']:.2%}, Macro F1 {ckpt['best_val_f1']:.4f}, validation loss {ckpt['best_val_loss']:.4f}. Checkpoint không chứa log sau epoch cuối cùng được lưu.")
            st.markdown('**Hàm loss:** CrossEntropyLoss với label smoothing theo cấu hình. **SVM/LR:** lọc HS bằng 0 trước khi fit; SVM có kiểm tra chéo StratifiedKFold 5 fold, shuffle, seed=42.')
            st.dataframe(pd.DataFrame(PREPROCESSING, columns=['Bước', 'Quy trình trong mã nguồn']), hide_index=True, width='stretch')
            st.caption('Các công thức NDVI/NDRE/GNDVI dùng vị trí kênh như mã nguồn (Red=2, RedEdge=3, NIR=4, Green=1). Không suy ra bước sóng từng band HS khi chưa có bảng hiệu chuẩn phổ.')
        with provenance:
            for artifact in project.get('artifacts', []):
                st.markdown('**' + escape(artifact['name']) + '**')
                st.caption(f"{artifact['bytes'] / 1024**2:.2f} MiB · {artifact['kind']}")
                st.code(artifact['sha256'], language='text')
            st.markdown('`.joblib` lưu SVM, Logistic Regression, trọng số và đường dẫn tham chiếu tới `.pth`. Trọng số SS-CFNet nằm trong `.pth`; cần cả hai tệp để phục vụ Hybrid đầy đủ.')
            if project:
                st.caption('Xuất kiểm định: ' + str(pd.Timestamp(project['generated_at']).tz_convert('Asia/Ho_Chi_Minh')))
                st.markdown('**SHA-256 manifest của lần kiểm định**')
                st.code(project['dataset']['manifest_sha256'], language='text')
                st.download_button('Tải hồ sơ thực nghiệm JSON', json.dumps(project, ensure_ascii=False, indent=2), 'agrivision_experiment_evidence.json', 'application/json', on_click='ignore')
            st.caption('Nguồn: src/models/model.py · src/modules/spectral.py · src/inference.py · src/hybrid_ensemble.py. Các báo cáo được xuất từ checkpoint và dataset cục bộ bằng export_experiment_report.py; không huấn luyện lại khi mở trang.')


def comparison(project):
    if not project.get('comparison'):
        return
    section_heading('02', 'Đối chiếu các thành phần', 'Cùng checkpoint và cùng manifest validation; phạm vi mẫu được ghi rõ.')
    common_n = project['comparison'][0]['common_nonzero_hs']['samples']
    common = st.toggle(f'So sánh trên cùng {common_n} mẫu có HS khác 0', value=True, key='comparison_common')
    rows = []
    for row in project['comparison']:
        value = row['common_nonzero_hs'] if common else row
        rows.append({'Mô hình': row['label'], 'Mẫu': value['samples'], 'Đúng': value['correct'],
                     'Accuracy': value['accuracy'], 'Macro F1': value['macro_f1']})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch', column_config={
        'Accuracy': st.column_config.NumberColumn(format='percent'),
        'Macro F1': st.column_config.NumberColumn(format='%.4f')})
    st.caption('SVM/LR không suy luận độc lập trên HS toàn số 0. Tắt công tắc để xem phạm vi riêng: DL/Hybrid 120 mẫu, SVM/LR 116 mẫu. TTA không bảo đảm tăng độ chính xác của nhánh DL; hiệu quả Hybrid được kiểm tra bằng phép trộn xác suất thực tế.')
    if common:
        st.caption('Bảng đang dùng tập con chung; chỉ số Hybrid ở phần tổng quan vẫn tính trên đủ 120 mẫu validation, gồm cả 4 mẫu HS bằng 0.')
    oof = project.get('checkpoint_metrics', {}).get('oof_svm_acc')
    if oof is not None:
        st.caption(f"OOF SVM lưu trong .joblib: {oof:.2%} trên train có HS khác 0 qua 5-fold CV; đây là một chỉ số khác với validation ở bảng trên.")
