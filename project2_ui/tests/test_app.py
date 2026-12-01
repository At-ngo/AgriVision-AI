from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def button(app, label):
    return next(b for b in app.button if b.label == label)


def run(app, widget=None):
    # Streamlit 1.52 exposes single-selection values as scalars in AppTest,
    # while its ButtonGroup serializer expects the frontend's index-array shape.
    for group in app.button_group:
        if not isinstance(group.value, list):
            group.set_value([] if group.value is None else [group.value])
    return (widget if widget is not None else app).run()


class AppFlowTests(unittest.TestCase):
    def setUp(self):
        from core.config import CLASSES
        from core.service import DemoAnalysisService
        def prediction(client, request):
            result = DemoAnalysisService().analyze(request)
            return {"prediction": result.predicted_class, "confidence": result.confidence,
                    "probabilities": result.probabilities, "model_name": "Test API Mock", "mock_mode": True,
                    "mode": request.mode, "inference_time_ms": 12, "diagnosis": {}, "warnings": []}
        backend = {"available": True, "health": {"supported_modes": ["rgb", "multimodal"],
                   "active_model": "Test API Mock", "mock_mode": True, "model_loaded": False},
                   "classes": [{"name": name} for name in CLASSES]}
        for patcher in (patch("components.backend_status", return_value=backend),
                        patch("core.api.ApiClient.predict", autospec=True, side_effect=prediction),
                        patch("core.api.ApiClient.experiments", return_value={"runs": []})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def test_analysis_rerun_does_not_duplicate_and_sample_invalidates_result(self):
        app = self.app
        run(app, button(app, "Phân tích mẫu").click())
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["history"]), 1)
        self.assertIsNotNone(app.session_state["current_result"])
        self.assertFalse(app.session_state["analysis_pending"])
        self.assertEqual(app.session_state["current_result"].mode, "multimodal")
        self.assertFalse(any(group.key == "mode_selector" for group in app.button_group))
        run(app)
        self.assertEqual(len(app.session_state["history"]), 1)
        run(app, app.selectbox(key="sample_selector").set_value("rust"))
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["current_result"])
        run(app, button(app, "Phân tích mẫu").click())
        self.assertEqual(len(app.session_state["history"]), 2)
        run(app, app.slider[0].set_value(3))
        self.assertIsNotNone(app.session_state["current_result"])
        self.assertEqual(len(app.session_state["history"]), 2)

    def test_history_navigation_filter_and_delete(self):
        app = self.app
        run(app, button(app, "Phân tích mẫu").click())
        run(app, app.switch_page("views/history.py"))
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["history"]), 1)
        run(app, app.text_input[0].set_value("not-a-file"))
        self.assertEqual(len(app.dataframe[0].value), 0)
        run(app, app.text_input[0].set_value(""))
        run(app, button(app, "Xóa lượt này").click())
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["history"]), 0)
        self.assertIsNone(app.session_state["current_result"])
        run(app, app.switch_page("views/analysis.py"))
        self.assertFalse(app.exception)

    def test_reset_keeps_history_and_upload_state_disables_analysis(self):
        app = self.app
        run(app, button(app, "Phân tích mẫu").click())
        run(app, button(app, "Bắt đầu lượt mới").click())
        self.assertEqual(len(app.session_state["history"]), 1)
        self.assertIsNone(app.session_state["current_result"])
        run(app, app.button_group(key="source_selector").set_value(["Tải tệp của bạn"]))
        self.assertTrue(app.button(key="analyze_button").disabled)
        self.assertEqual(app.button(key="analyze_button").label, "Tải dữ liệu để bắt đầu")
        self.assertFalse(app.exception)

    def test_experiment_pages_and_no_silent_demo_fallback(self):
        app = self.app
        run(app, app.switch_page("views/experiments.py"))
        self.assertFalse(app.exception)
        run(app, app.radio(key="experiment_source").set_value("demo"))
        run(app, app.toggle[0].set_value(True))
        self.assertFalse(app.exception)
        run(app, app.radio(key="experiment_source").set_value("upload"))
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 0)
        self.assertEqual(len(app.get("file_uploader")), 3)

    def test_api_failure_does_not_create_history(self):
        from core.api import ApiError
        with patch("core.api.ApiClient.predict", side_effect=ApiError("Máy chủ không phản hồi")):
            run(self.app, button(self.app, "Phân tích mẫu").click())
        self.assertFalse(self.app.exception)
        self.assertIsNone(self.app.session_state["current_result"])
        self.assertEqual(len(self.app.session_state["history"]), 0)
        self.assertFalse(self.app.session_state["analysis_pending"])
        self.assertFalse(button(self.app, "Phân tích mẫu").disabled)
        self.assertTrue(any("Máy chủ không phản hồi" in item.value for item in self.app.error))

    def test_server_reports_are_read_from_api_artifacts(self):
        from core.experiments import demo_artifacts
        artifacts = demo_artifacts()
        catalog = {'runs': [{'id': 'fixture|final_val', 'label': 'API report fixture',
                            'artifacts': {name: 'fixture/' + name for name in artifacts}}]}
        with patch('core.api.ApiClient.experiments', return_value=catalog), patch(
            'core.api.ApiClient.artifact', side_effect=lambda run_id, name: artifacts[name]):
            run(self.app, self.app.switch_page('views/experiments.py'))
        self.assertFalse(self.app.exception)
        reports = [item.value for item in self.app.dataframe if 'precision' in item.value.columns]
        self.assertEqual(len(reports), 1)
        self.assertEqual(int(reports[0].iloc[0]['support']), 40)
        self.assertGreaterEqual(len(self.app.get('plotly_chart')), 3)

    def test_lost_connection_clears_current_result_but_keeps_history(self):
        app = self.app
        run(app, button(app, "Phân tích mẫu").click())
        offline = {"available": False, "health": {}, "classes": [], "error": "Không kết nối"}
        with patch("components.backend_status", return_value=offline):
            run(app)
        self.assertFalse(app.exception)
        self.assertTrue(app.button(key="analyze_button").disabled)
        self.assertIsNone(app.session_state["current_result"])
        self.assertEqual(len(app.session_state["history"]), 1)

    def test_real_spectral_server_has_no_rgb_or_synthetic_sample_choice(self):
        state = {"available": True, "health": {"supported_modes": ["multimodal"],
                 "active_model": "Spectral Ensemble", "mock_mode": False}, "classes": []}
        with patch("components.backend_status", return_value=state):
            run(self.app)
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.get("file_uploader")), 3)
        self.assertFalse(any(group.key == "mode_selector" for group in self.app.button_group))
        self.assertTrue(self.app.button(key="analyze_button").disabled)

    def test_rgb_only_backend_cannot_start_analysis(self):
        state = {"available": True, "health": {"supported_modes": ["rgb"],
                 "active_model": "RGB test", "mock_mode": False}, "classes": []}
        with patch("components.backend_status", return_value=state):
            run(self.app)
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.get("file_uploader")), 3)
        self.assertTrue(self.app.button(key="analyze_button").disabled)


if __name__ == "__main__":
    unittest.main()
