"""Playwright smoke test against a running real Hybrid/Spectral Ensemble system."""

import argparse
import json
from pathlib import Path
import re
import sys

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.samples import sample_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8501")
    args = parser.parse_args()
    output = ROOT / ".preview" / "integration"
    output.mkdir(parents=True, exist_ok=True)
    checks, errors = [], []
    expect.set_options(timeout=30000)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, reduced_motion="reduce")
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.base_url, wait_until="domcontentloaded")
        expect(page.get_by_text("Đã kết nối · Mô hình thật", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name="RGB", exact=True)).to_have_count(0)
        expect(page.locator('input[type="file"]')).to_have_count(3)
        action = page.locator('.st-key-analyze_button button')
        expect(action).to_be_disabled()
        files = sample_files("rust")
        for index, file in enumerate(files):
            page.locator('input[type="file"]').nth(index).set_input_files(
                {"name": file.name, "mimeType": "application/octet-stream", "buffer": file.data})
            expect(page.get_by_test_id("stFileUploader").nth(index).get_by_text(file.name, exact=True)).to_be_visible()
            expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
        expect(action).to_be_enabled()
        action.click()
        expect(page.locator('.prediction')).to_be_visible()
        expect(page.locator('.demo-notice')).to_have_count(0)
        with page.expect_download() as download:
            page.get_by_role("button", name=re.compile("Xuất kết quả JSON$")).click()
        result = json.loads(Path(download.value.path()).read_text(encoding="utf-8"))
        assert not result["is_demo"] and not result["mock_mode"]
        assert result["model"].startswith(("Hybrid Ensemble v6", "Spectral Ensemble")) and result["inference_time_ms"] > 0
        assert set(result["probabilities"]) == {"Health", "Other", "Rust"}
        page.screenshot(path=str(output / "analysis-desktop.png"), full_page=True)
        checks.append("Three uploads, real API inference and JSON export with provenance")

        page.get_by_role("link", name=re.compile("Lịch sử phân tích$")).click()
        expect(page.get_by_text("Chi tiết lượt phân tích", exact=True)).to_be_visible()
        expect(page.locator('.prediction')).to_be_visible()
        with page.expect_download() as download:
            page.get_by_role("button", name=re.compile("Xuất danh sách CSV$")).click()
        assert Path(download.value.path()).read_bytes().startswith(b"\xef\xbb\xbf")
        checks.append("History, model metadata and CSV export")

        page.get_by_role("link", name=re.compile("Mô hình & thực nghiệm$")).click()
        expect(page.get_by_text("Hybrid v6 · Accuracy", exact=True)).to_be_visible()
        expect(page.get_by_text("73.33%", exact=True)).to_be_visible()
        expect(page.get_by_text("AI Core qua API", exact=True)).to_be_visible()
        page.screenshot(path=str(output / "experiments-desktop.png"), full_page=True)
        checks.append("Real checkpoint metrics with explicit Hybrid evaluation scope")

        page.get_by_role("link", name=re.compile("Phân tích ảnh$")).click()
        expect(page.locator('.prediction')).to_be_visible()
        page.locator('input[type="file"]').nth(1).set_input_files(
            {"name": files[1].name, "mimeType": "application/octet-stream", "buffer": b"broken"})
        expect(action).to_be_disabled()
        expect(page.locator('.prediction')).to_have_count(0)
        checks.append("Invalid spectrum clears stale prediction and prevents inference")

        mobile = browser.new_page(viewport={"width": 375, "height": 812}, is_mobile=True,
                                  has_touch=True, reduced_motion="reduce")
        mobile.goto(args.base_url, wait_until="domcontentloaded")
        expect(mobile.locator('input[type="file"]')).to_have_count(3)
        collapse = mobile.get_by_test_id("stSidebarCollapseButton").get_by_role("button")
        if mobile.get_by_test_id("stSidebar").get_attribute("aria-expanded") == "true":
            collapse.click()
        expect(mobile.get_by_test_id("stExpandSidebarButton")).to_be_visible()
        assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        mobile.screenshot(path=str(output / "analysis-mobile.png"), full_page=True)
        mobile.get_by_test_id("stExpandSidebarButton").click()
        mobile.get_by_role("link", name=re.compile("Lịch sử phân tích$")).click()
        expect(mobile.get_by_role("heading", name="Lịch sử phân tích", exact=True)).to_be_visible()
        checks.append("375px layout and mobile navigation")
        assert not errors, errors
        (output / "results.json").write_text(json.dumps({"checks": checks, "errors": errors}, indent=2), encoding="utf-8")
        print(json.dumps(checks, indent=2))
        browser.close()


if __name__ == "__main__":
    main()
