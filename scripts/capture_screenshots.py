"""Capture real screenshots of the CaptureIQ3D web UI with headless Edge/Chrome.

The script starts the actual FastAPI application, imports the bundled demo
project through the browser UI, runs a real CPU analysis, captures screenshots
at each stage and verifies that every export button downloads a non-empty file.

No mock data, no fabricated screenshots.  Requires a locally installed
Microsoft Edge or Google Chrome (both are common on Windows).  Uses the
Chrome DevTools Protocol over ``websockets`` (already a FastAPI/uvicorn
dependency), so no Selenium/Playwright install is needed.

Usage:
    python scripts/capture_screenshots.py
    python scripts/capture_screenshots.py --dataset demo_mixed --output docs/screenshots

The browser is driven headless; nothing is published or uploaded.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.request import urlopen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from captureiq import __version__  # noqa: E402

BROWSER_CANDIDATES = [
    os.environ.get("CAPTUREIQ_BROWSER", ""),
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/usr/bin/microsoft-edge",
    "/usr/bin/google-chrome",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


def find_browser() -> str:
    for candidate in BROWSER_CANDIDATES:
        if candidate and os.path.isfile(candidate):
            return candidate
    raise SystemExit(
        "No Edge/Chrome executable found. Set CAPTUREIQ_BROWSER to the browser path."
    )


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_http(url: str, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        try:
            opener = None
            from urllib.request import build_opener, ProxyHandler
            opener = build_opener(ProxyHandler({}))
            with opener.open(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001 - retry until timeout
            last_error = exc
        time.sleep(0.2)
    raise SystemExit(f"Service did not become ready at {url}: {last_error}")


def wait_for_devtools(port: int, timeout: float = 30.0) -> str:
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        try:
            from urllib.request import build_opener, ProxyHandler
            opener = build_opener(ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{port}/json/list", timeout=2) as response:
                targets = json.loads(response.read().decode("utf-8"))
            pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
            if pages:
                return pages[0]["webSocketDebuggerUrl"]
        except Exception as exc:  # noqa: BLE001 - retry until timeout
            last_error = exc
        time.sleep(0.2)
    raise SystemExit(f"DevTools did not become ready on port {port}: {last_error}")


class CDP:
    """Minimal synchronous Chrome DevTools Protocol client."""

    def __init__(self, ws_url: str) -> None:
        from websockets.sync.client import connect

        self.ws = connect(ws_url, max_size=64 * 1024 * 1024, legacy=True)
        self.next_id = 0

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001 - best effort teardown
            pass

    def cmd(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> Dict[str, Any]:
        self.next_id += 1
        message_id = self.next_id
        self.ws.send(json.dumps({"id": message_id, "method": method, "params": params or {}}))
        deadline = time.time() + timeout
        while time.time() < deadline:
            raw = self.ws.recv(timeout=max(0.1, deadline - time.time()))
            message = json.loads(raw)
            if message.get("id") == message_id:
                if "error" in message:
                    raise RuntimeError(f"CDP {method} failed: {message['error']}")
                return message.get("result", {})
        raise TimeoutError(f"CDP command timed out: {method}")

    def eval(self, expression: str, timeout: float = 30.0) -> Any:
        result = self.cmd(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
                "userGesture": True,
            },
            timeout=timeout,
        )
        if result.get("exceptionDetails"):
            raise RuntimeError(
                "JavaScript error: "
                + json.dumps(result["exceptionDetails"].get("exception", result["exceptionDetails"]))[:500]
            )
        return result.get("result", {}).get("value")

    def wait_until(self, expression: str, description: str, timeout: float = 120.0, interval: float = 0.25) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.eval(expression):
                return
            time.sleep(interval)
        raise TimeoutError(f"Timed out waiting for {description}")

    def screenshot(self, path: str, full_page: bool = True) -> None:
        params: Dict[str, Any] = {"format": "png"}
        if full_page:
            metrics = self.cmd("Page.getLayoutMetrics")
            size = metrics.get("cssContentSize") or metrics.get("contentSize")
            params["captureBeyondViewport"] = True
            params["clip"] = {
                "x": 0,
                "y": 0,
                "width": float(size["width"]),
                "height": float(size["height"]),
                "scale": 1,
            }
        result = self.cmd("Page.captureScreenshot", params)
        data = base64.b64decode(result["data"])
        with open(path, "wb") as handle:
            handle.write(data)


def start_server(db_path: str, port: int):
    import threading

    import uvicorn

    from captureiq.api.app import create_app

    app = create_app(db_path=db_path)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="captureiq-screenshot-server", daemon=True)
    thread.start()
    wait_for_http(f"http://127.0.0.1:{port}/api/status")
    return server, thread


def launch_browser(executable: str, debug_port: int, user_data_dir: str) -> subprocess.Popen:
    args = [
        executable,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--no-proxy-server",
        "--window-size=1400,1000",
        f"--user-data-dir={user_data_dir}",
        f"--remote-debugging-port={debug_port}",
        "about:blank",
    ]
    return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_for_file(directory: str, suffix: str, timeout: float = 20.0) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        matches = [
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if name.endswith(suffix) and not name.endswith(".crdownload")
        ]
        if matches:
            latest = max(matches, key=os.path.getmtime)
            # Give the browser a moment to flush the file.
            size = os.path.getsize(latest)
            time.sleep(0.2)
            if size > 0 and os.path.getsize(latest) == size:
                return latest
        time.sleep(0.25)
    raise TimeoutError(f"Download did not appear: *{suffix} in {directory}")


def capture(dataset: str, output_dir: str, port: int) -> dict:
    dataset_dir = os.path.abspath(dataset)
    images_dir = os.path.join(dataset_dir, "images")
    if not os.path.isdir(images_dir):
        raise SystemExit(f"Dataset has no images/ directory: {dataset_dir}")

    os.makedirs(output_dir, exist_ok=True)
    executable = find_browser()

    work_dir = tempfile.mkdtemp(prefix="captureiq_screens_")
    db_path = os.path.join(work_dir, "analysis.db")
    downloads_dir = os.path.join(work_dir, "downloads")
    os.makedirs(downloads_dir, exist_ok=True)
    profile_dir = os.path.join(work_dir, "browser-profile")
    os.makedirs(profile_dir, exist_ok=True)

    server, server_thread = start_server(db_path, port)
    debug_port = free_port()
    browser = launch_browser(executable, debug_port, profile_dir)
    cdp = None
    report: Dict[str, Any] = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "application_version": __version__,
        "browser": os.path.basename(executable),
        "dataset": os.path.basename(dataset_dir),
        "screenshots": [],
        "export_downloads": [],
        "viewport": {"width": 1400, "height": 1000},
        "notes": [
            "Screenshots show the live application with the bundled demo dataset.",
            "The demo dataset is synthetic/derived and has no real camera poses.",
        ],
    }

    try:
        cdp = CDP(wait_for_devtools(debug_port))
        cdp.cmd("Page.enable")
        cdp.cmd("Runtime.enable")
        cdp.cmd(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1400, "height": 1000, "deviceScaleFactor": 1, "mobile": False},
        )
        cdp.cmd("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
        cdp.wait_until("document.readyState === 'complete'", "page load")
        cdp.wait_until(
            "document.querySelector('#server-status') && document.querySelector('#server-status').textContent.includes('Online')",
            "online status badge",
        )
        time.sleep(0.8)

        shot = os.path.join(output_dir, "01-dashboard.png")
        cdp.screenshot(shot, full_page=True)
        report["screenshots"].append({"file": os.path.basename(shot), "state": "empty dashboard"})

        # --- Import the demo project through the UI -------------------------
        cdp.eval(
            "(() => { const el = document.querySelector('#project-path');"
            f" el.value = {json.dumps(dataset_dir)};"
            " el.dispatchEvent(new Event('input', { bubbles: true })); return el.value; })()"
        )
        cdp.eval("document.querySelector('#btn-import').click(); true")
        cdp.wait_until(
            "document.querySelectorAll('#projects-body tr').length > 0 &&"
            " document.querySelector('#projects-body').textContent.includes('proj_')",
            "imported project row",
        )
        cdp.wait_until(
            "document.querySelector('#config-info').textContent.includes('Configuring analysis')",
            "project selection",
        )
        # Let the success toast expire so it does not cover the table.
        time.sleep(4.5)

        shot = os.path.join(output_dir, "02-project-imported.png")
        cdp.screenshot(shot, full_page=True)
        report["screenshots"].append({"file": os.path.basename(shot), "state": "project imported and selected"})

        # --- Run the real analysis -------------------------------------------
        cdp.eval("document.querySelector('#n-features').value = '4096'; true")
        cdp.eval("document.querySelector('#match-threshold').value = '30'; true")
        cdp.eval("document.querySelector('#btn-analyze').click(); true")
        cdp.wait_until(
            "parseFloat(document.querySelector('#progress-bar-fill').style.width) > 0",
            "analysis progress",
            timeout=30,
        )
        cdp.eval("document.querySelector('#step-progress').scrollIntoView({block: 'center'}); true")
        time.sleep(0.6)
        shot = os.path.join(output_dir, "03-analysis-progress.png")
        cdp.screenshot(shot, full_page=False)
        report["screenshots"].append(
            {
                "file": os.path.basename(shot),
                "state": "analysis running",
                "progress_percent": cdp.eval(
                    "document.querySelector('#progress-percent').textContent"
                ),
                "progress_message": cdp.eval(
                    "document.querySelector('#progress-message').textContent"
                ),
            }
        )

        cdp.wait_until(
            "!document.querySelector('#results-actions').classList.contains('hidden') &&"
            " document.querySelector('#results-content').textContent.includes('Selected Subset')",
            "analysis results",
            timeout=180,
        )
        time.sleep(0.5)

        shot = os.path.join(output_dir, "04-results.png")
        cdp.eval("window.scrollTo(0, 0); true")
        time.sleep(0.3)
        cdp.screenshot(shot, full_page=True)
        report["screenshots"].append(
            {
                "file": os.path.basename(shot),
                "state": "results with selected subset and export actions",
                "status_message": cdp.eval(
                    "document.querySelector('#progress-message').textContent"
                ),
            }
        )

        # --- Verify the export buttons trigger real downloads -----------------
        cdp.cmd(
            "Browser.setDownloadBehavior",
            {"behavior": "allow", "downloadPath": downloads_dir, "eventsEnabled": True},
        )
        for fmt in ("csv", "json", "html", "pdf"):
            cdp.eval(f"document.querySelector('#btn-export-{fmt}').click(); true")
            path = wait_for_file(downloads_dir, f".{fmt}")
            report["export_downloads"].append(
                {"format": fmt, "filename": os.path.basename(path), "bytes": os.path.getsize(path)}
            )

        return report
    finally:
        if cdp is not None:
            cdp.close()
        browser.terminate()
        try:
            browser.wait(timeout=10)
        except subprocess.TimeoutExpired:
            browser.kill()
        server.should_exit = True
        server_thread.join(timeout=10)
        shutil.rmtree(work_dir, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="demo_project", help="Demo dataset directory (default: demo_project).")
    parser.add_argument("--output", default=os.path.join("docs", "screenshots"), help="Screenshot output directory.")
    parser.add_argument("--port", type=int, default=8765, help="Local application port (default: 8765).")
    args = parser.parse_args(argv)

    report = capture(args.dataset, args.output, args.port)
    report_path = os.path.join(args.output, "capture_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(f"Captured {len(report['screenshots'])} screenshots in {os.path.abspath(args.output)}")
    for item in report["screenshots"]:
        print(f"  {item['file']}: {item['state']}")
    for item in report["export_downloads"]:
        print(f"  export {item['format']}: {item['bytes']} bytes")
    print(f"Report: {os.path.abspath(report_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
