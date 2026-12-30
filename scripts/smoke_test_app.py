"""Phase 10: start the Streamlit app and run every page. Needs only app/requirements.txt.

Usage:
    python scripts/smoke_test_app.py              # the data this copy would use
    RISKLENS_APP_ROOT=demo python scripts/smoke_test_app.py
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
PAGES = ("portfolio", "risk", "prediction", "performance", "explainability", "about")


def check_server(timeout: float = 60) -> None:
    """The real server starts and reports that it is healthy."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(APP), "--server.headless", "true",
         "--server.address", "127.0.0.1", "--server.port", str(port)],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        start = time.perf_counter()
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
                    if r.read() == b"ok":
                        print(f"server healthy after {time.perf_counter() - start:.1f} s")
                        return
            except OSError:
                pass
            if server.poll() is not None or time.perf_counter() - start > timeout:
                raise SystemExit("the Streamlit server did not start")
            time.sleep(0.3)
    finally:
        server.terminate()
        server.wait(timeout=15)


def check_pages() -> None:
    for page in PAGES:
        start = time.perf_counter()
        at = AppTest.from_file(str(APP), default_timeout=60).run()
        if page != "portfolio":
            at = at.switch_page(f"views/{page}.py").run()
        problems = [e.message for e in at.exception] + [e.value for e in at.error]
        if problems or len(at.title) != 1:
            raise SystemExit(f"{page}: {problems or 'no title'}")
        print(f"{page:15} ok  {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    check_server()
    check_pages()
