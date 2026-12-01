"""Copy the internal validation samples and their labels without training a model."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile

from src.modules.splits import save_split_audit, split_dataset

ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "splits/seed42_val20/split_manifest.csv"
CLASSES = {"Health", "Other", "Rust"}


def read_manifest(path, rgb_dir, validation_rgb_dir=None):
    rows, names, stems = [], set(), set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"filename", "label", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest needs filename,label,split columns.")
        for row in reader:
            name, label, split = (row[key].strip() for key in ("filename", "label", "split"))
            if split == "validation":
                split = "val"
            if not name or "/" in name or "\\" in name or Path(name).name != name:
                raise ValueError(f"Invalid filename in manifest: {name!r}")
            if Path(name).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                raise ValueError(f"Invalid RGB extension: {name}")
            if label not in CLASSES or label != name.split("_")[0] or split not in {"train", "val"}:
                raise ValueError(f"Invalid label or split for {name}")
            name_key, stem_key = name.casefold(), Path(name).stem.casefold()
            if name_key in names or stem_key in stems:
                raise ValueError(f"Duplicate sample in manifest: {name}")
            names.add(name_key)
            stems.add(stem_key)
            source_dir = validation_rgb_dir if split == "val" and validation_rgb_dir else rgb_dir
            if not (source_dir / name).is_file():
                raise FileNotFoundError(f"Manifest sample missing from train/RGB: {name}")
            rows.append(dict(filename=name, label=label, split=split))
    if not any(row["split"] == "val" for row in rows):
        raise ValueError("Manifest has no validation samples.")
    return rows


def spectral_file(directory, stem):
    # Same format priority as the training dataset loader.
    for extension in (".npy", ".tif", ".tiff"):
        candidate = directory / (stem + extension)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing spectral file: {directory / stem} (.npy/.tif/.tiff)")


def export_validation(data_dir, output, manifest=DEFAULT_MANIFEST, recreate=False, seed=42, val_split=.2):
    data_dir, output, manifest = (Path(path).resolve() for path in (data_dir, output, manifest))
    train_dir = data_dir / "train"
    rgb_dir = train_dir / "RGB"
    validation_dir = data_dir / "validation"
    if not rgb_dir.is_dir():
        raise FileNotFoundError(f"Expected dataset folder: {rgb_dir}")
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new directory: {output}")
    if data_dir.is_relative_to(output) or any(output.is_relative_to(data_dir / part) for part in ("train", "val")):
        raise ValueError("Output must be separate from the train and Kaggle val source folders.")
    if recreate:
        if manifest.is_file():
            raise ValueError("An existing manifest is available. Omit --recreate to preserve its original split.")
        if not 0 < val_split < 1:
            raise ValueError("--val-split must be between 0 and 1.")
        train_files, val_files, mapping = split_dataset(str(rgb_dir), val_split=val_split, seed=seed)
        if not val_files or set(mapping) != CLASSES:
            raise ValueError("Dataset must include Health, Other and Rust with validation samples.")
        rows = [dict(filename=name, label=name.split("_")[0], split=split)
                for split, files in (("train", train_files), ("val", val_files)) for name in files]
        source = "recreated_unverified"
    else:
        if not manifest.is_file():
            raise FileNotFoundError(
                f"Training manifest not found: {manifest}. Supply the original with --manifest. "
                "Use --recreate only to reconstruct an unverified split from the same dataset and seed.")
        rows = read_manifest(manifest, rgb_dir, validation_dir / "RGB" if validation_dir.is_dir() else None)
        source = "provided_manifest"
    selected = [row for row in rows if row["split"] == "val"]
    plan = []
    for row in selected:
        name = row["filename"]
        selected_dir = validation_dir if validation_dir.is_dir() else train_dir
        rgb = selected_dir / "RGB" / name
        if not rgb.is_file():
            raise FileNotFoundError(str(rgb))
        plan.extend([(rgb, Path("RGB") / name),
                     (spectral_file(selected_dir / "MS", Path(name).stem), None),
                     (spectral_file(selected_dir / "HS", Path(name).stem), None)])
    # Preflight every input before creating the export. Never move the originals.
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".validation-export-", dir=output.parent))
    try:
        for original, relative in plan:
            relative = relative or Path(original.parent.name) / original.name
            destination = staging / relative
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(original, destination)
        with (staging / "ground_truth.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["Id", "Category"])
            writer.writeheader()
            writer.writerows({"Id": row["filename"], "Category": row["label"]} for row in selected)
        if recreate:
            save_split_audit(staging, train_files, val_files, mapping)
        else:
            shutil.copy2(manifest, staging / "split_manifest.csv")
        provenance = {"split_source": source, "checkpoint_split_verified": False,
                      "manifest_source": None if recreate else str(manifest),
                      "manifest_sha256": sha256((staging / "split_manifest.csv").read_bytes()).hexdigest(),
                      "seed": seed if recreate else None, "val_split": val_split if recreate else None,
                      "data_dir": str(data_dir), "validation_samples": len(selected),
                      "counts": dict(Counter(row["label"] for row in selected)),
                      "note": "Confirm that this manifest belongs to the checkpoint before reporting held-out accuracy."}
        (staging / "split_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
        # Rename only into an absent target; preserve a partial export if copying fails.
        staging.rename(output)
    except Exception:
        print(f"Incomplete export retained at: {staging}", file=sys.stderr)
        raise
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder containing train/RGB, train/MS, train/HS")
    parser.add_argument("--output", type=Path, default=ROOT / "Data/validation_export")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--recreate", action="store_true", help="Recreate an unverified split only when the original manifest is unavailable")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-split", type=float, default=.2)
    args = parser.parse_args()
    try:
        result = export_validation(args.data_dir, args.output, args.manifest, args.recreate, args.seed, args.val_split)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(1, f"Export failed: {exc}\n")
    print(f"Exported {result['validation_samples']} samples to {args.output.resolve()}")
    print(f"Per-class counts: {result['counts']}")
    if args.recreate:
        print("WARNING: Recreated split is NOT yet verified against the existing checkpoint.")
    print("Original training images were copied; they remain in place.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
