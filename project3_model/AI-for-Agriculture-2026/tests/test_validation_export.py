"""Validation export must preserve sources, pairing and split provenance."""

import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("validation_export", ROOT / "export_validation.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from src.modules.splits import load_physical_split


class ValidationExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "dataset"
        self.output = self.root / "validation"
        self.manifest = self.root / "original.csv"
        self.rows = []
        for modality in ("RGB", "MS", "HS"):
            (self.data / "train" / modality).mkdir(parents=True)
        for label in ("Health", "Other", "Rust"):
            for index in range(5):
                stem = f"{label}_hyper_{index}"
                self.rows.append(dict(filename=stem + ".png", label=label,
                                      split="val" if index == 1 else "train"))
                for modality, extension in (("RGB", ".png"), ("MS", ".tif"), ("HS", ".tif")):
                    (self.data / "train" / modality / (stem + extension)).write_bytes((modality + stem).encode())
        self.write_manifest()

    def write_manifest(self):
        with self.manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["filename", "label", "split"])
            writer.writeheader()
            writer.writerows(self.rows)

    def make_physical_split(self):
        for modality in ("RGB", "MS", "HS"):
            (self.data / "validation" / modality).mkdir(parents=True)
        for row in self.rows:
            if row["split"] != "val":
                continue
            row["split"] = "validation"
            for modality, extension in (("RGB", ".png"), ("MS", ".tif"), ("HS", ".tif")):
                name = Path(row["filename"]).stem + extension
                (self.data / "train" / modality / name).rename(self.data / "validation" / modality / name)
        self.write_manifest()

    def test_copy_uses_exact_manifest_keeps_bytes_and_exports_answers(self):
        result = module.export_validation(self.data, self.output, self.manifest)
        self.assertEqual(result["validation_samples"], 3)
        self.assertEqual(result["split_source"], "provided_manifest")
        self.assertEqual((self.output / "split_manifest.csv").read_bytes(), self.manifest.read_bytes())
        with (self.output / "ground_truth.csv").open(newline="") as handle:
            answers = list(csv.DictReader(handle))
        self.assertEqual({row["Category"] for row in answers}, {"Health", "Other", "Rust"})
        for row in self.rows:
            for modality, extension in (("RGB", ".png"), ("MS", ".tif"), ("HS", ".tif")):
                filename = Path(row["filename"]).stem + extension
                original = self.data / "train" / modality / filename
                exported = self.output / modality / filename
                self.assertTrue(original.is_file())
                self.assertEqual(exported.exists(), row["split"] == "val")
                if exported.exists():
                    self.assertEqual(original.read_bytes(), exported.read_bytes())

    def test_missing_modality_fails_before_creating_output(self):
        (self.data / "train/HS/Health_hyper_1.tif").unlink()
        with self.assertRaises(FileNotFoundError):
            module.export_validation(self.data, self.output, self.manifest)
        self.assertFalse(self.output.exists())

    def test_missing_manifest_never_silently_recreates(self):
        self.manifest.unlink()
        with self.assertRaises(FileNotFoundError):
            module.export_validation(self.data, self.output, self.manifest)
        self.assertFalse(self.output.exists())

    def test_recreation_is_deterministic_and_explicitly_unverified(self):
        self.manifest.unlink()
        result = module.export_validation(self.data, self.output, self.manifest, recreate=True)
        second = self.root / "second_export"
        module.export_validation(self.data, second, self.manifest, recreate=True)
        self.assertEqual((self.output / "ground_truth.csv").read_bytes(), (second / "ground_truth.csv").read_bytes())
        self.assertEqual(result["counts"], {"Health": 1, "Other": 1, "Rust": 1})
        self.assertEqual(result["split_source"], "recreated_unverified")
        self.assertFalse(json.loads((self.output / "split_provenance.json").read_text())["checkpoint_split_verified"])

    def test_existing_output_and_existing_manifest_are_protected(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(FileExistsError):
            module.export_validation(self.data, self.output, self.manifest)
        self.assertEqual(sentinel.read_text(), "keep")
        with self.assertRaises(ValueError):
            module.export_validation(self.data, self.root / "new", self.manifest, recreate=True)

    def test_labels_duplicates_and_paths_in_manifest_are_validated(self):
        for invalid in (dict(filename="../Rust.png"), dict(label="Rust"), dict(split="test")):
            original = self.rows[0].copy()
            self.rows[0].update(invalid)
            self.write_manifest()
            with self.assertRaises(ValueError):
                module.export_validation(self.data, self.output, self.manifest)
            self.rows[0] = original
        self.rows.append(self.rows[0].copy())
        self.write_manifest()
        with self.assertRaises(ValueError):
            module.export_validation(self.data, self.output, self.manifest)

    def test_physical_drive_split_preserves_manifest_order_and_reads_validation_alias(self):
        self.make_physical_split()
        train, val, mapping = load_physical_split(
            self.data / "train/RGB", self.data / "validation/RGB", self.manifest)
        self.assertEqual(train, [row["filename"] for row in self.rows if row["split"] == "train"])
        self.assertEqual(val, [row["filename"] for row in self.rows if row["split"] == "validation"])
        self.assertEqual(mapping, {"Health": 0, "Other": 1, "Rust": 2})
        result = module.export_validation(self.data, self.output, self.manifest)
        self.assertEqual(result["validation_samples"], 3)
        self.assertTrue((self.output / "RGB/Health_hyper_1.png").is_file())

    def test_physical_split_rejects_extra_samples_instead_of_resplitting(self):
        self.make_physical_split()
        (self.data / "train/RGB/Rust_hyper_999.png").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "do not match"):
            load_physical_split(self.data / "train/RGB", self.data / "validation/RGB", self.manifest)

    def test_physical_split_rejects_sample_overlap(self):
        self.make_physical_split()
        (self.data / "train/RGB/Health_hyper_1.png").write_bytes(b"overlap")
        with self.assertRaisesRegex(ValueError, "same sample"):
            load_physical_split(self.data / "train/RGB", self.data / "validation/RGB", self.manifest)


if __name__ == "__main__":
    unittest.main()
