"""Versioned launch defaults without relying on an ignored .streamlit folder."""

from pathlib import Path
import subprocess
import sys

from core.config import THEME


def main():
    command = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("app.py")),
               "--server.maxUploadSize=50", "--browser.gatherUsageStats=false", "--server.address=127.0.0.1",
               "--client.toolbarMode=minimal"]
    command.extend(f"--theme.{key}={value}" for key, value in THEME.items())
    command.extend(sys.argv[1:])
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
