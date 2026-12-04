"""Take the README's pictures of the Lab, from the real Lab on the committed results.

    uv run --with playwright playwright install chromium      (once)
    uv run --with playwright python tools/screenshots.py

Starts the Lab on a free port, opens it in a headless browser at a fixed window size, and saves
one picture a tab to `docs/img/`.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
WINDOW = {"width": 1400, "height": 900}
TABS = {  # tab label -> (file name, window height)
    "Leaderboard": ("lab-leaderboard.png", 900),
    "Over time": ("lab-over-time.png", 1180),
    "Error profile": ("lab-error-profile.png", 1250),
    "Forecast vs actual": ("lab-forecast-vs-actual.png", 1000),
    "Head-to-head": ("lab-head-to-head.png", 1000),
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    port = free_port()
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "lab" / "app.py"), "--server.address", "127.0.0.1",
         "--server.port", str(port), "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, env={**os.environ, "LAB_ROOT": str(ROOT)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport=WINDOW, device_scale_factor=1, color_scheme="dark")
            for _ in range(60):  # the server needs a moment
                try:
                    page.goto(f"http://127.0.0.1:{port}", wait_until="networkidle")
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(0.5)
            page.get_by_role("tab", name="Leaderboard").wait_for(timeout=60_000)
            for label, (name, height) in TABS.items():
                page.set_viewport_size({"width": WINDOW["width"], "height": height})
                page.get_by_role("tab", name=label).click()
                page.wait_for_timeout(2500)  # the charts draw
                page.screenshot(path=str(OUT / name))
                print("saved", OUT / name)
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    main()
