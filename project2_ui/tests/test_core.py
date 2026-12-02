from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import CLASSES
from core.data import InputError, InputFile, band_preview, decode_rgb, decode_spectral, validate_bundle
from core.experiments import demo_artifacts, read_confusion, read_history, read_report
from core.samples import sample_bundle, sample_files, sample_zip
from core.service import DemoAnalysisService, history_csv, result_json


def npy_file(array, modality="MS", name="sample.npy"):
    buffer = BytesIO()
    np.save(buffer, array)
    return InputFile(name, modality, buffer.getvalue())


class DataTests(unittest.TestCase):
    def test_uav_hs_sample_archive_synthesizes_ms_and_rgb(self):
        hs_sample, _ = sample_files("rust")
        with ZipFile(BytesIO(sample_zip("rust"))) as archive:
            hs_input = InputFile(hs_sample.name, "HS", archive.read(f"HS/{hs_sample.name}"))
        decoded = [decode_spectral(hs_input)]
        bundle = validate_bundle("multimodal", decoded)
        self.assertEqual(bundle.files[0].array.shape, (125, 64, 64))
        self.assertEqual(bundle.rgb_array.shape, (64, 64, 3))
        self.assertEqual(bundle.ms_array.shape, (5, 64, 64))
        self.assertEqual(bundle.hs_model_array.shape, (125, 32, 32))
        self.assertEqual(bundle.pipeline_route, "64x64_direct_ms_rgb_compress_hs32")

    def test_uav_hs_32x32_upscales_ms_and_rgb_cleanly(self):
        arr32 = np.arange(125 * 32 * 32, dtype=np.uint16).reshape(125, 32, 32)
        decoded = [decode_spectral(npy_file(arr32, "HS", "uav32.npy"))]
        bundle = validate_bundle("multimodal", decoded)
        self.assertEqual(bundle.pipeline_route, "32x32_upscale_ms_rgb_keep_hs32")
        self.assertEqual(bundle.rgb_array.shape, (64, 64, 3))
        self.assertEqual(bundle.ms_array.shape, (5, 64, 64))
        self.assertEqual(bundle.hs_model_array.shape, (125, 32, 32))

    def test_channel_first_and_last_npy_and_tiff(self):
        for modality, channels in (("MS", 5), ("HS", 125)):
            canonical = np.arange(channels * 8 * 9, dtype="float32").reshape(channels, 8, 9)
            for array in (canonical, canonical.transpose(1, 2, 0)):
                with self.subTest(modality=modality, shape=array.shape):
                    decoded = decode_spectral(npy_file(array, modality))
                    np.testing.assert_array_equal(decoded.array, canonical)
                    buffer = BytesIO()
                    tifffile.imwrite(buffer, array, photometric="minisblack")
                    decoded = decode_spectral(InputFile("sample.tif", modality, buffer.getvalue()))
                    np.testing.assert_array_equal(decoded.array, canonical)

    def test_malformed_images_and_spectra_are_recoverable(self):
        for parser, source in ((decode_rgb, InputFile("bad.png", "RGB", b"broken")),
                               (decode_spectral, InputFile("bad.tif", "HS", b"broken")),
                               (decode_spectral, InputFile("bad.npy", "MS", b"broken"))):
            with self.subTest(name=source.name), self.assertRaises(InputError):
                parser(source)

    def test_wrong_channels_nonfinite_and_object_rejected(self):
        for array in (np.zeros((4, 8, 9)), np.full((5, 8, 9), np.nan),
                      np.full((5, 8, 9), np.inf), np.full((5, 8, 9), "x", dtype=object)):
            with self.subTest(dtype=array.dtype), self.assertRaises(InputError):
                decode_spectral(npy_file(array))

    def test_oversized_array_header_rejected_before_allocation(self):
        buffer = BytesIO()
        np.lib.format.write_array_header_1_0(buffer, {"shape": (125, 100_000, 100_000),
                                                     "fortran_order": False, "descr": "<f4"})
        with self.assertRaisesRegex(InputError, "128 MB"):
            decode_spectral(InputFile("huge.npy", "HS", buffer.getvalue()))

    def test_invalid_modality_for_multimodal_bundle_rejected(self):
        rgb_file = sample_bundle("health", "rgb").files
        with self.assertRaises(InputError):
            validate_bundle("multimodal", [])
        with self.assertRaisesRegex(InputError, "HS"):
            validate_bundle("multimodal", rgb_file)

    def test_constant_band_preview_is_valid(self):
        preview = band_preview(np.ones((5, 8, 9)), 0)
        self.assertEqual(preview.shape, (8, 9))
        self.assertEqual(preview.dtype, np.uint8)
        self.assertEqual(int(preview.sum()), 0)


class ServiceTests(unittest.TestCase):
    def test_demo_is_stable_with_fresh_run_identity(self):
        service = DemoAnalysisService()
        for mode in ("rgb", "multimodal"):
            for key, label in (("health", "Health"), ("rust", "Rust"), ("other", "Other")):
                request = sample_bundle(key, mode)
                first, second = service.analyze(request), service.analyze(request)
                self.assertEqual(first.probabilities, second.probabilities)
                uploaded = service.analyze(replace(request, origin="upload"))
                self.assertEqual(first.probabilities, uploaded.probabilities)
                self.assertNotEqual(first.id, second.id)
                self.assertEqual(first.predicted_class, label)
                self.assertAlmostEqual(sum(first.probabilities.values()), 1)
                self.assertTrue(first.is_demo)
                self.assertIn("+07:00", first.created_at)
                self.assertTrue(json.loads(result_json(first))["is_demo"])

    def test_exports_label_demo_and_escape_spreadsheet_formulas(self):
        request = sample_bundle("health", "rgb")
        request.files[0] = replace(request.files[0], source=replace(request.files[0].source, name="=danger.png"))
        result = DemoAnalysisService().analyze(request)
        exported = history_csv([result])
        self.assertTrue(exported.startswith(b"\xef\xbb\xbf"))
        text = exported.decode("utf-8-sig")
        self.assertIn("'=danger.png", text)
        self.assertIn("Dữ liệu minh họa", text)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.files = demo_artifacts()

    def test_pipeline_formats_and_cross_consistent_report(self):
        history = read_history(self.files["training_history.csv"])
        report, accuracy = read_report(self.files["final_val_classification_report.json"])
        matrix = read_confusion(self.files["final_val_confusion_matrix.csv"])
        self.assertEqual(len(history), 20)
        self.assertAlmostEqual(accuracy, np.trace(matrix) / matrix.to_numpy().sum())
        self.assertEqual(int(report[report["Lớp"].isin(CLASSES)].support.sum()), matrix.to_numpy().sum())

    def test_bad_epoch_percent_accuracy_and_missing_columns(self):
        frame = read_history(self.files["training_history.csv"])
        for mutate in (lambda f: f.assign(epoch=1), lambda f: f.assign(val_acc=95),
                       lambda f: f.assign(train_loss=-1), lambda f: f.drop(columns="epoch")):
            with self.assertRaises(InputError):
                read_history(mutate(frame).to_csv(index=False).encode())

    def test_invalid_report_and_confusion_rejected(self):
        with self.assertRaises(InputError):
            read_report(b"[]")
        report = json.loads(self.files["final_val_classification_report.json"])
        report["Rust"]["precision"] = 2
        with self.assertRaises(InputError):
            read_report(json.dumps(report).encode())
        matrix = read_confusion(self.files["final_val_confusion_matrix.csv"])
        matrix.iloc[0, 0] = -1
        with self.assertRaises(InputError):
            read_confusion(matrix.to_csv().encode())

    def test_prediction_report_preserves_ground_truth_and_checks_probability_consistency(self):
        from core.experiments import read_predictions
        valid = b'Id,actual,prediction,confidence,Health,Other,Rust\na.png,Rust,Health,0.7,0.7,0.2,0.1\n'
        frame = read_predictions(valid)
        self.assertFalse(bool(frame.iloc[0]['correct']))
        for invalid in (valid.replace(b',0.7,0.7', b',0.9,0.7'), valid.replace(b',Health,0.7', b',Other,0.7')):
            with self.assertRaises(InputError):
                read_predictions(invalid)


if __name__ == "__main__":
    unittest.main()
