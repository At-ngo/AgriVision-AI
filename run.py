"""Launch the integrated API and Streamlit UI; stop both with Ctrl+C."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler
from project2_ui.core.config import THEME

ROOT = Path(__file__).resolve().parent


def free_port(port):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} is already in use. Choose another port.") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=8501)
    parser.add_argument("--mock", action="store_true", help="Explicit API mock mode for connection testing")
    args = parser.parse_args()
    if args.api_port == args.ui_port or not all(1 <= p <= 65535 for p in (args.api_port, args.ui_port)):
        parser.error("Use different ports in the range 1..65535")
    processes = []
    try:
        free_port(args.api_port)
        free_port(args.ui_port)
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        if args.mock:
            env["MOCK_MODE"] = "true"
        env["AGRIVISION_API_URL"] = f"http://127.0.0.1:{args.api_port}/api/v1"
        api = subprocess.Popen([
            sys.executable, "-m", "uvicorn", "app.main:app", "--app-dir", str(ROOT / "project1_api"),
            "--host", "127.0.0.1", "--port", str(args.api_port),
        ], cwd=ROOT, env=env)
        processes.append(api)
        opener = build_opener(ProxyHandler({}))
        deadline = time.monotonic() + 120
        while True:
            if api.poll() is not None:
                raise RuntimeError("API failed to start. Install requirements and check the error above.")
            try:
                with opener.open(env["AGRIVISION_API_URL"] + "/health", timeout=2) as response:
                    health = json.load(response)
                print(f"API ready: {health['active_model']}; modes={health['supported_modes']}", flush=True)
                break
            except (URLError, TimeoutError):
                if time.monotonic() > deadline:
                    raise RuntimeError("API startup timed out")
                time.sleep(.25)
        ui_command = [sys.executable, "-m", "streamlit", "run", str(ROOT / "project2_ui" / "app.py"),
                      f"--server.port={args.ui_port}", "--server.headless=true", "--server.address=127.0.0.1",
                      "--server.maxUploadSize=50", "--browser.gatherUsageStats=false", "--client.toolbarMode=minimal"]
        ui_command.extend(f"--theme.{key}={value}" for key, value in THEME.items())
        ui = subprocess.Popen(ui_command, cwd=ROOT, env=env)
        processes.append(ui)
        print(f"AgriVision UI: http://localhost:{args.ui_port} | API docs: http://localhost:{args.api_port}/docs", flush=True)
        while all(process.poll() is None for process in processes):
            time.sleep(.5)
        raise RuntimeError("A service stopped. Review the output above.")
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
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


if __name__ == "__main__":
    raise SystemExit(main())
