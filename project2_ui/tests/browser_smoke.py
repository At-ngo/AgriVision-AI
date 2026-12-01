"""Run against a local server: python tests/browser_smoke.py [--base-url URL].

Requires an existing Playwright + Chromium installation. No packages are installed.
Screenshots and test summary are written to the ignored .preview directory.
"""

import argparse
import json
from pathlib import Path
import re
import sys

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.experiments import demo_artifacts
from core.samples import sample_files


def main():
    expect.set_options(timeout=20_000)
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8501")
    args = parser.parse_args()
    output = ROOT / ".preview"
    output.mkdir(exist_ok=True)
    checks = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1366, "height": 768}, device_scale_factor=1)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.base_url, wait_until="domcontentloaded")
        analyze = page.locator('.st-key-analyze_button button')
        expect(analyze).to_be_enabled(timeout=30_000)
        expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
        page.evaluate("document.fonts.ready")
        assert analyze.bounding_box()["y"] + analyze.bounding_box()["height"] < 768
        assert page.get_by_test_id('stSidebar').evaluate('e=>e.scrollHeight<=e.clientHeight')
        footer_box = page.locator('.sidebar-footer').bounding_box()
        assert footer_box['y'] + footer_box['height'] <= 768 - 12
        expect(page.locator('.hero,.topline,.demo-pill,.sidebar-note')).to_have_count(0)
        expect(page.locator('.demo-notice')).to_have_count(0)
        expect(page.locator('.skeleton-row')).to_have_count(3)
        checks.append("768px laptop: action above fold, compact sidebar, one functional heading and result skeleton")
        page.screenshot(path=str(output / "desktop.png"), full_page=True)
        analyze.click()
        expect(page.locator('.prediction')).to_be_visible()
        expect(page.locator('.demo-notice')).to_have_count(1)
        with page.expect_download() as download:
            page.get_by_role("button", name=re.compile("Xuất kết quả JSON$")).click()
        result = json.loads(Path(download.value.path()).read_text(encoding="utf-8"))
        assert result["is_demo"] and result["mock_mode"]
        assert result["mode"] == "multimodal"
        checks.append("Multimodal sample analysis and JSON export")

        page.get_by_test_id("stSelectbox").first.click()
        page.get_by_role("option", name="Lá có dấu hiệu gỉ sắt", exact=True).click()
        expect(page.get_by_role("tab", name="Đa phổ · MS", exact=True)).to_be_visible()
        expect(page.locator('.prediction')).to_have_count(0)
        page.get_by_role("tab", name="Đa phổ · MS", exact=True).click()
        expect(page.get_by_role("slider").first).to_be_visible()
        analyze.click()
        expect(page.locator('.prediction')).to_be_visible()
        checks.append("Multimodal sample, band preview and stale-result clearing")

        page.get_by_role("button", name="Tải tệp của bạn", exact=True).click()
        expect(analyze).to_be_disabled()
        expect(analyze).to_contain_text("Tải dữ liệu để bắt đầu")
        translated = page.get_by_test_id('stFileUploaderDropzone').first.evaluate("e=>({text:getComputedStyle(e.querySelector('[data-testid=stFileUploaderDropzoneInstructions] > div > span:first-child'),'::after').content, button:getComputedStyle(e.querySelector('button'),'::after').content})")
        assert "Kéo thả tệp" in translated['text'] and "Chọn tệp" in translated['button']
        checks.append("Vietnamese native upload copy and actionable disabled state")
        files = sample_files("rust")
        for index, file in enumerate(files):
            page.locator('input[type="file"]').nth(index).set_input_files({
                "name": file.name, "mimeType": "image/png" if index == 0 else "application/octet-stream", "buffer": file.data,
            })
            expect(page.get_by_test_id("stFileUploader").nth(index).get_by_text(file.name, exact=True)).to_be_visible()
            expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
        expect(analyze).to_be_enabled()
        analyze.click()
        expect(page.locator('.prediction')).to_be_visible()
        with page.expect_download() as uploaded_download:
            page.get_by_role("button", name=re.compile("Xuất kết quả JSON$")).click()
        uploaded_result = json.loads(Path(uploaded_download.value.path()).read_text(encoding="utf-8"))
        assert uploaded_result["mode"] == "multimodal" and uploaded_result["mock_mode"]
        page.screenshot(path=str(output / "multimodal.png"), full_page=True)
        checks.append("Uploaded RGB + MS + HS bundle")

        page.get_by_role("link", name=re.compile("Lịch sử phân tích$")).click()
        expect(page.get_by_text("Chi tiết lượt phân tích", exact=True)).to_be_visible()
        search = page.get_by_role("textbox", name="Tìm tên tệp", exact=True)
        search.fill("not-a-file")
        search.press("Enter")
        expect(page.get_by_text("Không có kết quả phù hợp. Hãy đổi bộ lọc hoặc tên tệp tìm kiếm.")).to_be_visible()
        search.fill("")
        search.press("Enter")
        expect(page.get_by_text("Chi tiết lượt phân tích", exact=True)).to_be_visible()
        with page.expect_download() as download:
            page.get_by_role("button", name=re.compile("Xuất danh sách CSV$")).click()
        csv_data = Path(download.value.path()).read_bytes()
        assert csv_data.startswith(b"\xef\xbb\xbf")
        page.screenshot(path=str(output / "history.png"), full_page=True)
        checks.append("History navigation, filter and CSV download")

        page.get_by_role("link", name=re.compile("Phân tích ảnh$")).click()
        expect(analyze).to_be_enabled()
        expect(page.locator('.prediction')).to_be_visible()
        page.locator('input[type="file"]').nth(1).set_input_files({"name": "broken.npy", "mimeType": "application/octet-stream", "buffer": b"not numpy"})
        expect(page.get_by_test_id("stAlert")).to_be_visible()
        expect(analyze).to_be_disabled()
        expect(page.locator('.prediction')).to_have_count(0)
        checks.append("Upload persistence across pages and invalid-file handling")

        page.get_by_role("link", name=re.compile("Mô hình & thực nghiệm$")).click()
        page.get_by_text("Số liệu minh họa", exact=True).click()
        expect(page.get_by_text("Accuracy theo epoch", exact=True)).to_be_visible()
        page.get_by_role("tab", name="Ma trận nhầm lẫn", exact=True).click()
        page.get_by_text("Hiển thị tỷ lệ theo nhãn thực tế", exact=True).click()
        page.get_by_role("tab", name="Huấn luyện", exact=True).click()
        page.screenshot(path=str(output / "experiments.png"), full_page=True)
        page.get_by_text("Tệp thực nghiệm của bạn", exact=True).click()
        expect(page.get_by_text("Chờ tệp kết quả", exact=True).first).to_be_visible()
        for index, (name, data) in enumerate(demo_artifacts().items()):
            page.locator('input[type="file"]').nth(index).set_input_files({"name": name, "mimeType": "application/json" if name.endswith("json") else "text/csv", "buffer": data})
            expect(page.get_by_test_id("stFileUploader").nth(index).get_by_text(name, exact=True)).to_be_visible()
            expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
        expect(page.get_by_text("Accuracy theo epoch", exact=True)).to_be_visible()
        expect(page.get_by_test_id("stException")).to_have_count(0)
        page.get_by_role("tab", name="Đánh giá theo lớp", exact=True).click()
        expect(page.get_by_text("F1 trung bình", exact=True)).to_be_visible()
        page.get_by_role("tab", name="Ma trận nhầm lẫn", exact=True).click()
        expect(page.get_by_text("Hiển thị tỷ lệ theo nhãn thực tế", exact=True)).to_be_visible()
        checks.append("Experiment demo and all three pipeline report uploads")

        page.get_by_role("link", name=re.compile("Lịch sử phân tích$")).click()
        page.get_by_role("button", name=re.compile("Xóa toàn bộ lịch sử$")).click()
        expect(page.get_by_role("dialog")).to_be_visible()
        page.get_by_role("button", name="Giữ lại", exact=True).click()
        expect(page.get_by_text("Chi tiết lượt phân tích", exact=True)).to_be_visible()
        page.get_by_role("button", name=re.compile("Xóa toàn bộ lịch sử$")).click()
        page.get_by_role("button", name="Xác nhận xóa", exact=True).click()
        expect(page.get_by_text("Chưa có lượt phân tích", exact=True)).to_be_visible()
        checks.append("Clear-history dialog cancel and confirm")

        mobile_context = browser.new_context(viewport={"width": 375, "height": 812}, is_mobile=True, has_touch=True, reduced_motion="reduce")
        mobile = mobile_context.new_page()
        mobile.goto(args.base_url, wait_until="domcontentloaded")
        expect(mobile.get_by_role("button", name=re.compile("Phân tích mẫu$"))).to_be_enabled(timeout=30_000)
        collapse = mobile.get_by_test_id("stSidebarCollapseButton").get_by_role("button")
        if mobile.get_by_test_id("stSidebar").get_attribute("aria-expanded") == "true":
            collapse.click()
            mobile.wait_for_function("document.querySelector('[data-testid=stSidebar]').getBoundingClientRect().right<=1")
        expect(mobile.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
        expect(mobile.get_by_test_id("stExpandSidebarButton")).to_be_visible()
        mobile.screenshot(path=str(output / "mobile.png"), full_page=True)
        assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "Mobile page overflows horizontally"
        mobile.get_by_role("button", name=re.compile("Phân tích mẫu$")).click()
        expect(mobile.locator('.prediction')).to_be_visible()
        mobile.get_by_test_id("stExpandSidebarButton").click()
        mobile.get_by_role("link", name=re.compile("Lịch sử phân tích$")).click()
        expect(mobile.get_by_role("heading", name="Lịch sử phân tích", exact=True)).to_be_visible()
        checks.append("Mobile sidebar can reopen and navigate after the framework menu is hidden")
        checks.append("375px mobile layout, reduced motion and analysis")
        assert not errors, errors
        summary = {"checks": checks, "browser_errors": errors, "screenshots": str(output)}
        (output / "browser-results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        browser.close()


if __name__ == "__main__":
    main()
