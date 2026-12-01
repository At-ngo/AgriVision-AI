"""Read the reporting formats emitted by project3_model without loading torch."""

from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from core.config import CLASSES
from core.data import InputError, check_size

REPORT_LIMIT = 5 * 1024 * 1024


def _csv(data, **kwargs):
    check_size(data, REPORT_LIMIT)
    try:
        return pd.read_csv(BytesIO(data), encoding="utf-8-sig", **kwargs)
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise InputError("Không đọc được CSV UTF-8. Hãy dùng tệp xuất từ pipeline.") from exc


def read_history(data):
    frame = _csv(data)
    required = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
    if not set(required).issubset(frame.columns):
        raise InputError("CSV cần các cột: " + ", ".join(required) + ".")
    if frame.empty or len(frame) > 10_000:
        raise InputError("Lịch sử cần từ 1 đến 10.000 epoch.")
    try:
        values = frame[required].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise InputError("Epoch và các chỉ số huấn luyện phải là số.") from exc
    if not np.isfinite(values.to_numpy()).all():
        raise InputError("Lịch sử chứa giá trị trống, NaN hoặc vô cực.")
    epochs = values["epoch"]
    if (epochs <= 0).any() or (epochs % 1 != 0).any() or epochs.duplicated().any():
        raise InputError("Epoch phải là số nguyên dương và không trùng nhau.")
    if ((values[["train_acc", "val_acc"]] < 0) | (values[["train_acc", "val_acc"]] > 1)).any().any():
        raise InputError("Accuracy trong CSV phải nằm trong khoảng 0–1, không phải 0–100.")
    if (values[["train_loss", "val_loss"]] < 0).any().any():
        raise InputError("Loss không được âm.")
    for name in ('lr', 'epoch_time_sec'):
        if name in frame:
            try:
                column = pd.to_numeric(frame[name], errors='raise')
                if not np.isfinite(column).all() or (column < 0).any():
                    raise ValueError
                values[name] = column
            except (TypeError, ValueError):
                raise InputError(f'Cột {name} cần chứa số hữu hạn không âm.')
    return values.sort_values("epoch").reset_index(drop=True)


def read_report(data):
    check_size(data, REPORT_LIMIT)
    try:
        report = json.loads(data.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise InputError("Classification report cần là JSON UTF-8 hợp lệ.") from exc
    if not isinstance(report, dict) or not set(CLASSES).issubset(report):
        raise InputError("JSON cần đủ ba lớp: " + ", ".join(CLASSES) + ".")
    rows = []
    try:
        for label in (*CLASSES, "macro avg", "weighted avg"):
            if label not in report:
                continue
            metrics = report[label]
            row = {key: float(metrics[key]) for key in ("precision", "recall", "f1-score", "support")}
            if not all(np.isfinite(list(row.values()))) or any(not 0 <= row[key] <= 1 for key in ("precision", "recall", "f1-score")):
                raise ValueError
            if row["support"] < 0 or row["support"] % 1:
                raise ValueError
            rows.append({"Lớp": label, **row})
        accuracy = None if "accuracy" not in report else float(report["accuracy"])
        if accuracy is not None and (not np.isfinite(accuracy) or not 0 <= accuracy <= 1):
            raise ValueError
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise InputError("Report có chỉ số không hợp lệ: precision/recall/F1/accuracy cần trong 0–1, support là số nguyên không âm.") from exc
    return pd.DataFrame(rows), accuracy


def read_confusion(data):
    frame = _csv(data, index_col=0)
    if list(frame.index).count(CLASSES[0]) != 1 or set(frame.index) != set(CLASSES) or set(frame.columns) != set(CLASSES) or frame.shape != (3, 3):
        raise InputError("Ma trận cần đúng 3 hàng và 3 cột mang tên Health, Rust, Other; cột đầu là nhãn thực tế.")
    try:
        frame = frame.loc[list(CLASSES), list(CLASSES)].apply(pd.to_numeric, errors="raise")
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any() or (values > 1_000_000_000).any() or values.sum() == 0:
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise InputError("Ma trận cần số đếm nguyên không âm và ít nhất một mẫu.") from exc
    return frame.astype("int64")


def read_predictions(data):
    frame = _csv(data)
    required = ['Id', 'actual', 'prediction', 'confidence', *CLASSES]
    if frame.empty or len(frame) > 100_000 or not set(required).issubset(frame):
        raise InputError('CSV đối chiếu cần Id, actual, prediction, confidence và xác suất ba lớp.')
    if frame.Id.duplicated().any() or frame.Id.isna().any() or not frame.actual.isin(CLASSES).all() or not frame.prediction.isin(CLASSES).all():
        raise InputError('Tên mẫu phải duy nhất và nhãn cần thuộc Health/Other/Rust.')
    try:
        probabilities = frame[list(CLASSES)].apply(pd.to_numeric, errors='raise')
        confidence = pd.to_numeric(frame.confidence, errors='raise')
        values = probabilities.to_numpy()
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or not np.allclose(values.sum(axis=1), 1, atol=.002):
            raise ValueError
        maximum = probabilities.max(axis=1).to_numpy()
        selected = np.array([probabilities.loc[i, name] for i, name in zip(frame.index, frame.prediction)])
        if not np.allclose(confidence, maximum, atol=.002) or not np.allclose(selected, maximum, atol=.002):
            raise ValueError
    except (ValueError, TypeError):
        raise InputError('Xác suất và nhãn dự đoán trong CSV đối chiếu không nhất quán.')
    frame[list(CLASSES)] = probabilities
    frame['confidence'] = confidence
    frame['correct'] = frame.actual == frame.prediction
    return frame


def demo_artifacts():
    epoch = np.arange(1, 21)
    history = pd.DataFrame({
        "epoch": epoch,
        "train_loss": .96 * np.exp(-epoch / 6) + .09,
        "val_loss": .88 * np.exp(-epoch / 5.8) + .18 + .015 * np.sin(epoch),
        "train_acc": .55 + .42 * (1 - np.exp(-epoch / 5)),
        "val_acc": .52 + .38 * (1 - np.exp(-epoch / 4.2)),
    })
    matrix = np.array([[36, 2, 2], [3, 35, 2], [2, 3, 35]])
    report = {}
    for i, label in enumerate(CLASSES):
        precision = matrix[i, i] / matrix[:, i].sum()
        recall = matrix[i, i] / matrix[i].sum()
        report[label] = {"precision": float(precision), "recall": float(recall),
                         "f1-score": float(2 * precision * recall / (precision + recall)),
                         "support": int(matrix[i].sum())}
    report["accuracy"] = float(np.trace(matrix) / matrix.sum())
    for name in ("macro avg", "weighted avg"):
        report[name] = {key: float(np.mean([report[c][key] for c in CLASSES])) for key in ("precision", "recall", "f1-score")}
        report[name]["support"] = int(matrix.sum())
    confusion = pd.DataFrame(matrix, columns=CLASSES, index=CLASSES)
    confusion.index.name = "actual\\pred"
    return {
        "training_history.csv": history.to_csv(index=False).encode(),
        "final_val_classification_report.json": json.dumps(report, indent=2).encode(),
        "final_val_confusion_matrix.csv": confusion.to_csv().encode(),
    }


def artifacts_zip():
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name, content in demo_artifacts().items():
            archive.writestr(name, content)
        archive.writestr("README.txt", "SYNTHETIC DEMO METRICS. Not actual training or evaluation results.\n")
    return buffer.getvalue()


def report_archive(artifacts):
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        for name, (_, content) in artifacts.items():
            if name in ('training_history.csv', 'final_val_classification_report.json', 'final_val_confusion_matrix.csv', 'validation_predictions.csv'):
                archive.writestr(name, content)
    return buffer.getvalue()
