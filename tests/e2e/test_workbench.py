"""End-to-end Playwright verification for the MemoryMesh Mission Control Next.js UI."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "apps" / "web"


def _wait_http_ok(url: str, timeout_s: float = 45.0) -> None:
    deadline = time.time() + timeout_s
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if 200 <= resp.status < 300:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_err = exc
        time.sleep(0.4)
    raise RuntimeError(f"Service at {url} did not become ready within {timeout_s}s: {last_err}")


def _terminate_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def test_mission_control_workbench_e2e():
    """Verify full MemoryMesh UI against live FastAPI backend with 14-event demo, tamper check, and tabs."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["TRANSFORMERS_NO_TF"] = "1"
    env["USE_TF"] = "0"

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    web_proc = subprocess.Popen(
        [npm_cmd, "run", "start", "--", "--port", "3000"],
        cwd=str(WEB_DIR),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )

    try:
        _wait_http_ok("http://127.0.0.1:8000/v1/health", timeout_s=60.0)
        _wait_http_ok("http://127.0.0.1:3000", timeout_s=45.0)

        page_errors: list[str] = []
        server_5xx: list[str] = []

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "response",
                lambda resp: server_5xx.append(f"{resp.status} {resp.url}") if resp.status >= 500 else None,
            )

            page.goto("http://localhost:3000", wait_until="domcontentloaded")
            page.get_by_text("Ledger Verified").wait_for(timeout=20000)
            load_btn = page.get_by_role("banner").get_by_role("button", name="Load Companion Demo (14)")
            expect(load_btn).to_be_enabled(timeout=20000)

            # 1. Run 14-event Companion Demo
            load_btn.click()
            expect(load_btn).to_be_enabled(timeout=30000)
            page.get_by_role("button", name="Active Memories (").wait_for(timeout=15000)
            page.get_by_role("button", name="Needs Review (").wait_for(timeout=15000)

            # 2. Tamper simulation & cryptographic detection
            tamper_btn = page.get_by_role("banner").get_by_role("button", name="Simulate Tamper")
            expect(tamper_btn).to_be_enabled(timeout=10000)
            tamper_btn.click()
            page.get_by_text("CRYPTOGRAPHIC TAMPER DETECTED").wait_for(timeout=15000)

            restore_btn = page.get_by_role("banner").get_by_role("button", name="Restore DB")
            expect(restore_btn).to_be_enabled(timeout=10000)
            restore_btn.click()
            page.get_by_text("CRYPTOGRAPHIC TAMPER DETECTED").wait_for(state="detached", timeout=15000)

            # 3. Switch across all 4 clean workspace tabs
            page.get_by_role("button", name="Memory Map").click()
            page.get_by_role("button", name="Blast-Radius DAG").click()
            page.get_by_role("button", name="Time Machine").click()
            page.get_by_text("2D Time Machine").wait_for(timeout=10000)
            page.get_by_role("button", name="Benchmarks").click()
            page.get_by_text("Accuracy & Leak Benchmarks").wait_for(timeout=10000)

            assert not page_errors, f"Uncaught page errors: {page_errors}"
            assert not server_5xx, f"Server 5xx errors: {server_5xx}"
            browser.close()
    finally:
        _terminate_tree(web_proc)
        _terminate_tree(api_proc)
