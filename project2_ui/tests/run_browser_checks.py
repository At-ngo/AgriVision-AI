"""Start owned test servers, exercise the real browser journey, and clean up."""

import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parents[2]


def main():
    from project2_ui.core.config import THEME
    output = ROOT / "project2_ui" / ".preview" / "integration"
    output.mkdir(parents=True, exist_ok=True)
    processes = []
    handles = []
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "MOCK_MODE": "false",
           "AGRIVISION_API_URL": "http://127.0.0.1:18000/api/v1"}
    try:
        commands = [
            [sys.executable, "-m", "uvicorn", "app.main:app", "--app-dir", str(ROOT / "project1_api"),
             "--host", "127.0.0.1", "--port", "18000"],
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "project2_ui" / "app.py"),
             "--server.address=127.0.0.1", "--server.port=18501", "--server.headless=true",
             "--browser.gatherUsageStats=false", "--server.maxUploadSize=50",
             *[f"--theme.{key}={value}" for key, value in THEME.items()]],
        ]
        for index, command in enumerate(commands):
            handle = (output / f"server-{index}.log").open("w", encoding="utf-8")
            handles.append(handle)
            processes.append(subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT))
        opener = build_opener(ProxyHandler({}))
        for url in (env["AGRIVISION_API_URL"] + "/health", "http://127.0.0.1:18501/_stcore/health"):
            deadline = time.monotonic() + 90
            while True:
                if any(process.poll() is not None for process in processes):
                    raise RuntimeError("A test server exited; inspect .preview/integration/server-*.log")
                try:
                    with opener.open(url, timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    pass
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Server did not become ready: {url}")
                time.sleep(.25)
        return subprocess.call([sys.executable, str(ROOT / "project2_ui/tests/browser_integration.py"),
                                "--base-url", "http://127.0.0.1:18501"], cwd=ROOT, env=env)
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
