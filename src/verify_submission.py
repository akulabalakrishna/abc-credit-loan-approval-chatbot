"""Check the ZIP, extract to a fresh path, and run the local release checks."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import socket
import sqlite3
from contextlib import closing
import subprocess
import sys
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

from package_submission import excluded

FORBIDDEN_PARTS = {"logs", ".venv", "__pycache__", ".git", "deployment", ".neon", ".codex", ".agents"}
FORBIDDEN_NAMES = {".env", ".env.local", "secrets.toml", "secrets.setup.toml", ".pii_salt"}
FORBIDDEN_SUFFIXES = {".db", ".sqlite", ".sqlite3", ".pem", ".key"}


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def check_archive(archive, destination):
    checksum = sha256(archive.read_bytes())
    sidecar = archive.with_name(archive.name + ".sha256").read_text(encoding="utf-8").split()[0]
    assert checksum == sidecar, "ZIP checksum differs"
    with ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        names = zipped.namelist()
        assert len(names) == len({name.casefold() for name in names}), "Duplicate archive entry"
        manifest = json.loads(zipped.read("submission_manifest.json"))
        outer = json.loads(archive.with_name("manifest.json").read_text(encoding="utf-8"))
        assert outer == manifest, "External and internal manifests differ"
        entries = {entry["path"]: entry for entry in manifest["files"]}
        assert len(entries) == len(manifest["files"])
        assert set(names) == entries.keys() | {"submission_manifest.json"}
        for name, entry in entries.items():
            path = PurePosixPath(name)
            assert not path.is_absolute() and ".." not in path.parts and ":" not in name and "\\" not in name
            assert not set(path.parts) & FORBIDDEN_PARTS
            assert path.name not in FORBIDDEN_NAMES and path.suffix not in FORBIDDEN_SUFFIXES
            assert not path.name.endswith(("-wal", "-shm")) and not excluded(path)
            content = zipped.read(name)
            assert len(content) == entry["bytes"] and sha256(content) == entry["sha256"], name
        zipped.extractall(destination)
    return checksum


def check_locked_dependencies(directory):
    requirements = (directory / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
    pinned = [line.split("==", 1) for line in requirements if line.strip()]
    for name, expected in pinned:
        assert version(name) == expected, f"{name} is installed at {version(name)}, expected {expected}"
    return len(pinned)


def check_frozen_inputs(directory):
    reports = directory / "reports"
    models = directory / "models"
    hashes = json.loads((reports / "frozen_artifact_hashes.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        assert sha256((models / name).read_bytes()) == expected, name
    metadata = json.loads((models / "metadata.json").read_text(encoding="utf-8"))
    assert sha256((directory / "data/training_data.csv").read_bytes()) == metadata["training_data"]["sha256"]


def stop_process(process):
    if process.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, check=False, timeout=15)
        else:
            process.terminate()
        process.wait(timeout=15)


def check_browser(port, chrome, password, audit_path):
    from measure_browser_latency import run
    from scenarios import EXPECTED
    from playwright.sync_api import expect, sync_playwright

    evidence = run(port, chrome, check_history=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chrome), headless=True)
        page = browser.new_page()
        page.set_default_timeout(45_000)
        page.goto(f"http://127.0.0.1:{port}/Admin")
        field = page.get_by_label("Admin password")
        expect(field).to_be_visible()
        audit = page.get_by_role("heading", name="Recent sessions (masked)", exact=True)
        expect(audit).to_have_count(0)
        field.fill("invalid-" + password)
        page.get_by_role("button", name="Sign in", exact=True).click()
        expect(page.get_by_text("Incorrect password.", exact=True)).to_be_visible()
        expect(audit).to_have_count(0)
        field.fill(password)
        page.get_by_role("button", name="Sign in", exact=True).click()
        expect(audit).to_be_visible()
        page.get_by_text("Saved internal model evaluation", exact=True).click()
        expect(page.get_by_text("13.3%", exact=True)).to_be_visible()
        browser.close()
    with closing(sqlite3.connect(audit_path)) as database:
        rows = database.execute(
            "SELECT decision, probability, policy_hits_json, model_input_json "
            "FROM sessions WHERE decision IS NOT NULL ORDER BY rowid"
        ).fetchall()
    assert len(rows) == len(evidence["runs"])
    for sample, (decision, probability, hits, model_input) in zip(evidence["runs"], rows):
        expected_decision, expected_probability, expected_flags = EXPECTED[sample["case"]]
        assert decision == expected_decision
        assert math.isclose(probability, expected_probability, rel_tol=0, abs_tol=1e-12)
        assert tuple(hit["code"] for hit in json.loads(hits) if hit["outcome"] == "review") == expected_flags
        assert re.fullmatch(r"\d{4}\*\*", json.loads(model_input)["Pincode"])
    evidence["audit_rows_verified"] = len(rows)
    evidence["history"] = "Collapsed by default. Opening the panel showed the masked transcript in all six journeys."
    evidence["admin"] = "Signed-out data hidden, wrong password rejected, masked sessions and internal metrics visible after sign-in."
    return evidence


def smoke_server(destination, environment, chrome=None):
    with socket.socket() as free_port:
        free_port.bind(("127.0.0.1", 0))
        port = free_port.getsockname()[1]
    cmd = [sys.executable, "-B", "-m", "streamlit", "run", "app/app.py",
           "--server.address", "127.0.0.1", "--server.port", str(port), "--server.headless", "true"]
    local = f"http://127.0.0.1:{port}"
    browser_password = token_urlsafe(18) if chrome else None
    browser_audit = destination / "browser-audit.db"
    if browser_password:
        environment = dict(environment, ADMIN_PASSWORD=browser_password, ABC_LOG_DB=str(browser_audit))
    server = subprocess.Popen(cmd, cwd=destination, env=environment,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 30
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(local + "/_stcore/health", timeout=1) as response:
                    assert response.status == 200 and response.read().strip() == b"ok"
                with urlopen(local, timeout=1) as response:
                    assert response.status == 200
                return check_browser(port, chrome, browser_password, browser_audit) if chrome else None
            except URLError:
                time.sleep(0.2)
        raise RuntimeError("Extracted Streamlit website did not become healthy")
    finally:
        stop_process(server)


def verify(archive, chrome=None):
    assert sys.version_info[:2] == (3, 11), "Verification requires Python 3.11"
    with TemporaryDirectory(prefix="ABC Credit clean extraction ") as directory:
        destination = Path(directory)
        archive_sha256 = check_archive(archive, destination)
        check_frozen_inputs(destination)
        lock_count = check_locked_dependencies(destination)
        environment = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1",
                           ABC_LOG_DB=str(destination / "test-audit.db"), ABC_PII_SALT="isolated-verification")
        for name in ("ADMIN_PASSWORD", "PYTHONPATH"):
            environment.pop(name, None)
        checks = {}
        commands = {
            "pip_check": ["-m", "pip", "check"],
            "tests": ["-m", "pytest", "-q", "--disable-warnings"],
            "scenarios": ["src/scenarios.py", "--output-dir", str(destination / "scenario-check")],
        }
        for name, command in commands.items():
            run = subprocess.run([sys.executable, "-B", *command], cwd=destination, env=environment,
                                 capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
            if run.returncode:
                raise RuntimeError(f"{name} failed:\n{run.stdout}\n{run.stderr}")
            checks[name] = run.stdout.strip()
        launch_env = dict(environment)
        if "OMP_NUM_THREADS" in os.environ:
            launch_env["OMP_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
        else:
            launch_env.pop("OMP_NUM_THREADS", None)
        browser = smoke_server(destination, launch_env, chrome)
        return {
            "verified_at": datetime.now(timezone.utc).isoformat(),
            "archive_sha256": archive_sha256,
            "manifest_hashes_verified": True,
            "private_file_exclusions_verified": True,
            "clean_extraction": True,
            "python": sys.version.split()[0],
            "venv": sys.prefix != sys.base_prefix,
            "pip_check": checks["pip_check"],
            "pinned_dependency_versions_verified": lock_count,
            "frozen_model_and_supplied_csv_hashes_verified": True,
            "tests": checks["tests"].splitlines()[-1],
            "real_data_scenarios": json.loads(checks["scenarios"])["cases"],
            "streamlit_health": True,
            **({"chrome_browser": browser} if browser else {}),
            "passed": True,
        }


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=root / "reports/submission_verification.json")
    parser.add_argument("--chrome", type=Path, help="Also replay all three cases and verify Admin using installed Chrome and optional Playwright")
    args = parser.parse_args()
    result = json.dumps(verify(args.archive.resolve(), args.chrome), indent=2)
    args.report.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
