"""Check the waiting UI against a real API through a test-only gated proxy.

Requires the API on port 8000, Playwright/Chromium, and the local validation data.
The gate controls response timing for assertions; production adds no delay.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
import time

import requests
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "project2_ui/.preview/loading"
STARTED, RELEASE = Event(), Event()
STATE = {"fail": False, "calls": 0}


class Proxy(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def forward(self, body=None):
        with requests.Session() as client:
            client.trust_env = False
            response = client.request(self.command, "http://127.0.0.1:8000" + self.path,
                                      data=body, headers={"Content-Type": self.headers.get("Content-Type", "")},
                                      timeout=45)
        self.respond(response.status_code, response.content,
                     response.headers.get("Content-Type", "application/json"))

    def respond(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.forward()

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        STATE["calls"] += 1
        STARTED.set()
        if not RELEASE.wait(25):
            self.respond(504, b'{"detail":"Loading test gate timed out"}')
        elif STATE["fail"]:
            self.respond(503, b'{"detail":"Loading test: temporarily unavailable"}')
        else:
            self.forward(body)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    Thread(target=proxy.serve_forever, daemon=True).start()
    env = {**os.environ, "PYTHONUTF8": "1",
           "AGRIVISION_API_URL": f"http://127.0.0.1:{proxy.server_port}/api/v1"}
    sys.path.insert(0, str(ROOT / "project2_ui"))
    from core.config import THEME
    command = [sys.executable, "-m", "streamlit", "run", str(ROOT / "project2_ui/app.py"),
               "--server.port=8502", "--server.address=127.0.0.1", "--server.headless=true",
               "--browser.gatherUsageStats=false", "--client.toolbarMode=minimal"]
    command += [f"--theme.{key}={value}" for key, value in THEME.items()]
    with (OUTPUT / "server.log").open("w", encoding="utf-8") as log:
        ui = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            with requests.Session() as client:
                client.trust_env = False
                for _ in range(100):
                    if ui.poll() is not None:
                        raise RuntimeError("Test UI did not start; see server.log")
                    try:
                        if client.get("http://127.0.0.1:8502/_stcore/health", timeout=1).ok:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(.1)
                else:
                    raise RuntimeError("Test UI startup timed out")
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                expect.set_options(timeout=20000)
                page.goto("http://127.0.0.1:8502")
                expect(page.locator('input[type="file"]')).to_have_count(1)
                data = ROOT / "project3_model/AI-for-Agriculture-2026/data_split/seed42_val20/validation"
                if not data.exists():
                    data = ROOT / "project3_model/AI-for-Agriculture-2026/Data/seed42_val20/validation"
                path = data / "HS" / "Health_hyper_7.tif"
                page.locator('input[type="file"]').first.set_input_files(str(path))
                expect(page.get_by_test_id("stFileUploader").first.get_by_text(path.name, exact=True)).to_be_visible()
                page.wait_for_timeout(650)  # Allow the upload callback's rerun to finish.
                expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")

                button = page.locator(".st-key-analyze_button button")
                for fail in (False, True, False):
                    STARTED.clear()
                    RELEASE.clear()
                    STATE["fail"] = fail
                    expect(button).to_be_enabled()
                    button.click()
                    expect(page.locator(".analysis-processing")).to_be_visible()
                    assert STARTED.wait(5), "Waiting panel must accompany a real API request"
                    expect(button).to_be_disabled()
                    expect(page.locator(".prediction")).to_have_count(0)
                    expect(page.locator(".probability-chart")).not_to_be_visible()
                    expect(page.locator('.st-key-analysis_right [data-testid="stDownloadButton"]')).not_to_be_visible()
                    expect(page.locator('.processing-scan img')).to_be_visible()
                    assert page.locator('.processing-scan img').evaluate("e=>e.complete&&e.naturalWidth>0")
                    page.evaluate("document.fonts.ready")
                    if STATE["calls"] == 1:
                        assert page.locator(".scan-sweep").evaluate("e=>getComputedStyle(e).animationName") == "scan-sweep"
                        page.screenshot(path=str(OUTPUT / "waiting-desktop.png"), full_page=True)
                        page.set_viewport_size({"width": 390, "height": 844})
                        expect(page.locator(".brand")).not_to_be_visible()
                        panel = page.locator(".analysis-processing").bounding_box()
                        assert panel["x"] >= 0 and panel["y"] >= 0
                        assert panel["y"] + panel["height"] <= 844
                        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                        page.screenshot(path=str(OUTPUT / "waiting-mobile.png"), full_page=True)
                        page.emulate_media(reduced_motion="reduce")
                        assert page.locator(".scan-sweep").evaluate("e=>getComputedStyle(e).animationName") == "none"
                        page.set_viewport_size({"width": 1440, "height": 1000})
                    RELEASE.set()
                    expect(page.locator(".analysis-processing")).to_have_count(0)
                    expect(button).to_be_enabled()
                    if fail:
                        expect(page.get_by_test_id("stAlert")).to_be_visible()
                        expect(page.locator(".prediction")).to_have_count(0)
                    else:
                        expect(page.locator(".prediction")).to_be_visible()
                        expect(page.get_by_test_id("stAlert")).to_have_count(0)
                    expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
                assert STATE["calls"] == 3, "One API request per button click, including retry"
                assert not errors, errors
                print("PASS: waiting animation, original image, mobile overlay, reduced motion, success/error/retry, no stale result or duplicate requests")
                browser.close()
        finally:
            RELEASE.set()
            ui.terminate()
            try:
                ui.wait(10)
            except subprocess.TimeoutExpired:
                ui.kill()
                ui.wait()
            proxy.shutdown()
            proxy.server_close()


if __name__ == "__main__":
    main()
