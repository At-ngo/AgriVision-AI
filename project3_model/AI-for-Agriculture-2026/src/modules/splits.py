"""Shared split manifest utilities; standard library only."""

import csv
import os
import random


def label_from_filename(fname):
    return os.path.basename(fname).split("_")[0]


def split_dataset(img_dir, val_split=0.2, seed=42):
    """
    Chia file list trong img_dir thành (train_files, val_files) theo tỉ lệ.

    Đảm bảo stratified: mỗi class được chia theo tỉ lệ val_split.
    Trả về 2 list filename (chưa load ảnh) và class_to_idx.

    Args:
        img_dir:   Thư mục chứa ảnh dạng 'ClassName_xxx.png'.
        val_split: Tỉ lệ validation (mặc định 0.2 = 20%).
        seed:      Random seed.

    Returns:
        train_files, val_files, class_to_idx
    """
    rng = random.Random(seed)

    all_files = sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    # Group by class
    class_files: dict[str, list] = {}
    for f in all_files:
        cls = label_from_filename(f)
        class_files.setdefault(cls, []).append(f)

    # Build class_to_idx từ toàn bộ tập (không chỉ train)
    all_labels = sorted(class_files.keys())
    class_to_idx = {c: i for i, c in enumerate(all_labels)}

    if val_split <= 0:
        return all_files, [], class_to_idx
    if val_split >= 1:
        raise ValueError(f"val_split phải nhỏ hơn 1.0, hiện tại: {val_split}")

    train_files, val_files = [], []
    for cls, files in sorted(class_files.items()):
        shuffled = files[:]
        rng.shuffle(shuffled)
        if len(shuffled) == 1:
            n_val = 0
        else:
            n_val = max(1, int(len(shuffled) * val_split))
            n_val = min(n_val, len(shuffled) - 1)
        val_files.extend(shuffled[:n_val])
        train_files.extend(shuffled[n_val:])

    return train_files, val_files, class_to_idx


def load_split_manifest(manifest_path, img_dir=None, validation_img_dir=None):
    """
    Load a fixed train/val split from CSV.

    Expected columns:
        filename,label,split

    This keeps experiments comparable because every run uses the same split
    instead of reshuffling train/validation files.
    """
    train_files, val_files = [], []
    labels = set()
    seen = set()

    with open(manifest_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"filename", "label", "split"}
        missing_cols = required - set(reader.fieldnames or [])
        if missing_cols:
            raise ValueError(
                f"Split manifest thiếu cột {sorted(missing_cols)}: {manifest_path}"
            )

        for row in reader:
            fname = row["filename"].strip()
            label = row["label"].strip()
            split_name = row["split"].strip().lower()
            if split_name == "validation":
                split_name = "val"
            if not fname or not label:
                raise ValueError(f"Split manifest có dòng thiếu filename/label: {row}")
            if fname in seen:
                raise ValueError(f"Split manifest bị trùng filename: {fname}")
            if os.path.basename(fname) != fname or "/" in fname or "\\" in fname:
                raise ValueError(f"Manifest filename must not contain a directory: {fname}")
            if label != label_from_filename(fname):
                raise ValueError(f"Manifest label disagrees with filename: {fname}")
            seen.add(fname)
            labels.add(label)

            source_dir = validation_img_dir if split_name == "val" and validation_img_dir else img_dir
            if source_dir is not None and not os.path.exists(os.path.join(source_dir, fname)):
                raise FileNotFoundError(
                    f"Manifest sample missing from {source_dir}: {fname}"
                )

            if split_name == "train":
                train_files.append(fname)
            elif split_name == "val":
                val_files.append(fname)
            else:
                raise ValueError(
                    f"Split manifest chỉ hỗ trợ split=train/val, nhận '{split_name}'"
                )

    class_to_idx = {c: i for i, c in enumerate(sorted(labels))}
    return train_files, val_files, class_to_idx


def load_physical_split(train_rgb_dir, validation_rgb_dir, manifest_path=None):
    """Use the supplied physical holdout and reject drift from its manifest."""
    def images(directory):
        return sorted(name for name in os.listdir(directory)
                      if name.lower().endswith((".png", ".jpg", ".jpeg")))
    actual_train, actual_val = images(train_rgb_dir), images(validation_rgb_dir)
    if set(actual_train) & set(actual_val):
        raise ValueError("Train and validation contain the same sample filenames")
    if manifest_path:
        train_files, val_files, mapping = load_split_manifest(
            manifest_path, img_dir=train_rgb_dir, validation_img_dir=validation_rgb_dir)
        if set(train_files) != set(actual_train) or set(val_files) != set(actual_val):
            raise ValueError("Physical train/validation folders do not match the supplied manifest")
        return train_files, val_files, mapping
    labels = sorted({label_from_filename(name) for name in actual_train + actual_val})
    return actual_train, actual_val, {label: index for index, label in enumerate(labels)}


def split_class_summary(train_files, val_files, class_to_idx):
    """Return per-class counts so the split can be audited."""
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    rows = []
    for idx in sorted(idx_to_class):
        class_name = idx_to_class[idx]
        train_count = sum(1 for f in train_files if label_from_filename(f) == class_name)
        val_count = sum(1 for f in val_files if label_from_filename(f) == class_name)
        total = train_count + val_count
        rows.append({
            "class_name": class_name,
            "total": total,
            "train": train_count,
            "val": val_count,
            "val_ratio": (val_count / total) if total else 0.0,
        })
    return rows


def print_split_summary(train_files, val_files, class_to_idx):
    """Print compact split distribution by class."""
    rows = split_class_summary(train_files, val_files, class_to_idx)
    print("[Split] Stratified train/val distribution:")
    print("  class       total  train    val  val_ratio")
    for row in rows:
        print(
            f"  {row['class_name']:<10}"
            f"{row['total']:>5}"
            f"{row['train']:>7}"
            f"{row['val']:>7}"
            f"{row['val_ratio']:>10.2%}"
        )


def save_split_audit(output_dir, train_files, val_files, class_to_idx):
    """Save split manifest and class summary as CSV artifacts."""
    os.makedirs(output_dir, exist_ok=True)

    manifest_path = os.path.join(output_dir, "split_manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label", "split"])
        writer.writeheader()
        for split_name, files in (("train", train_files), ("val", val_files)):
            for fname in files:
                writer.writerow({
                    "filename": fname,
                    "label": label_from_filename(fname),
                    "split": split_name,
                })

    summary_path = os.path.join(output_dir, "split_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_name", "total", "train", "val", "val_ratio"],
        )
        writer.writeheader()
        writer.writerows(split_class_summary(train_files, val_files, class_to_idx))

    return manifest_path, summary_path
