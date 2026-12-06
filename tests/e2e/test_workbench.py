"""End-to-end Playwright verification for the MemoryMesh Split-Screen Multi-Turn UI."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "apps" / "web"


def _kill_port(port: int) -> None:
    if os.name != "nt":
        return
    ps_cmd = (
        f"Get-NetTCPConnection -LocalPort {port} -ErrorAction SilentlyContinue | "
        "ForEach-Object { if ($_.OwningProcess -gt 0) { taskkill /F /T /PID $_.OwningProcess 2>$null | Out-Null } }"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True)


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


def test_split_screen_multi_turn_workbench_e2e():
    """Verify split-screen multi-turn chat, live tool calls, graph views, dark mode, conflict resolution, and tamper check."""
    for port in (8000, 3000):
        _kill_port(port)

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

            # 1. Play full 7-turn multi-turn conversation in left pane & verify tool calls render
            play_btn = page.get_by_role("button", name="Play 7-Turn Demo")
            expect(play_btn).to_be_enabled(timeout=20000)
            play_btn.click()
            page.get_by_text("All 7 Turns Complete").wait_for(timeout=60000)
            page.get_by_text("Save & Verify Memory").first.wait_for(timeout=10000)

            # 2. Send a live follow-up message in the multi-turn chat composer
            chat_input = page.get_by_label("Chat message input")
            chat_input.fill("What Python runtime does Server A use in prod?")
            page.get_by_label("Send message").click()
            page.get_by_text("Search Verified Memory").first.wait_for(timeout=45000)

            # 3. Toggle Dark Mode cleanly
            theme_btn = page.get_by_role("button", name="Switch to dark mode")
            theme_btn.click()
            expect(page.locator("html")).to_have_class(re.compile(r"\bdark\b"))

            # 4. Resolve EU Service conflict in Inspector
            page.get_by_role("button", name="1 Conflict Waiting").click()
            accept_btn = page.get_by_role("button", name="Accept 180 days (eu_policy_sec)").first
            expect(accept_btn).to_be_enabled(timeout=10000)
            accept_btn.click()
            accept_btn.wait_for(state="detached", timeout=15000)

            # 5. Switch Top Graph to Impact Flow & Bottom Tray across vs Naive RAG and Time & Lab
            page.get_by_role("button", name="Impact Flow", exact=True).click()
            page.get_by_role("button", name="Simulate What Breaks").wait_for(timeout=10000)
            page.get_by_role("button", name="Memory Map", exact=True).click()

            page.get_by_role("button", name="vs Naive RAG", exact=True).click()
            page.get_by_text("Naive Vector RAG").first.wait_for(timeout=10000)

            page.get_by_role("button", name="Time & Lab", exact=True).click()
            page.get_by_text("2D Time-Travel Check").wait_for(timeout=10000)
            page.get_by_role("button", name="MeshBench & Health", exact=True).click()
            page.get_by_role("button", name="Run MeshBench").wait_for(timeout=10000)

            # 6. Tamper simulation & restore from header pill
            page.get_by_role("banner").get_by_role("button", name="Ledger Verified").click()
            tampered_btn = page.get_by_role("banner").get_by_role("button", name="Tamper Detected · Click to Restore")
            tampered_btn.wait_for(timeout=15000)
            tampered_btn.click()
            page.get_by_role("banner").get_by_role("button", name="Ledger Verified").wait_for(timeout=15000)

            assert not page_errors, f"Uncaught page errors: {page_errors}"
            assert not server_5xx, f"Server 5xx errors: {server_5xx}"
            browser.close()
    finally:
        _terminate_tree(web_proc)
        _terminate_tree(api_proc)
        for port in (8000, 3000):
            _kill_port(port)
