"""Compare fresh and later browser submissions with timed scoring and SQLite writes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, time

from measure_browser_latency import run
from verify_submission import check_archive, sha256, stop_process

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((ROOT / "reports/scenarios.json").read_text(encoding="utf-8"))["cases"]


def serve(directory, port, trace, trace_browser):
    """Time successful calls in an isolated server without logging any applicant inputs."""
    sys.path[:0] = [str(directory / "app"), str(directory / "src")]
    import scorer
    from logger import ChatLogger
    from streamlit.web import cli

    original_bundle = scorer.load_bundle
    original_score = scorer.score_row
    original_decide = scorer.decide
    original_end = ChatLogger.end_session
    record = {}
    timed_bundle = None
    deltas = []
    if trace_browser:
        from streamlit.runtime.runtime import Runtime
        from streamlit.runtime.scriptrunner.script_runner import ScriptRunner
        from streamlit.watcher.local_sources_watcher import LocalSourcesWatcher

        original_enqueue = ScriptRunner._enqueue_forward_msg
        rendering_trace = trace.with_suffix(".deltas.jsonl")
        delivery_trace = trace.with_suffix(".delivery.jsonl")
        watcher_trace = trace.with_suffix(".watcher.jsonl")
        original_send = Runtime._send_message
        original_watch = LocalSourcesWatcher.update_watched_modules

        def is_next_steps(message):
            return (message.HasField("delta")
                    and message.delta.new_element.HasField("markdown")
                    and "**Next steps" in message.delta.new_element.markdown.body)

        def send(runtime, session, message):
            if "scoring_ms" in record and is_next_steps(message):
                with delivery_trace.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(time() * 1000) + "\n")
            return original_send(runtime, session, message)

        def update_watched_modules(watcher):
            started = perf_counter()
            started_epoch = time() * 1000
            try:
                return original_watch(watcher)
            finally:
                elapsed_ms = (perf_counter() - started) * 1000
                if elapsed_ms >= 20:
                    with watcher_trace.open("a", encoding="utf-8") as output:
                        output.write(json.dumps([started_epoch, elapsed_ms]) + "\n")

        Runtime._send_message = send
        LocalSourcesWatcher.update_watched_modules = update_watched_modules

        def enqueue(runner, message):
            if "audit_finished_epoch_ms" in record and not record.get("render_captured") and message.HasField("delta"):
                delta = message.delta
                kind = delta.WhichOneof("type")
                name = delta.new_element.WhichOneof("type") if kind == "new_element" else kind
                now = time() * 1000
                marker = "next_steps" if is_next_steps(message) else name
                deltas.append([now, marker])
                if name == "button" and delta.new_element.button.label == "Restart application":
                    with rendering_trace.open("a", encoding="utf-8") as output:
                        output.write(json.dumps(deltas) + "\n")
                    record["render_captured"] = True
                    deltas.clear()
            original_enqueue(runner, message)

        ScriptRunner._enqueue_forward_msg = enqueue

    def timed(key, function):
        def call(*args, **kwargs):
            started = perf_counter()
            result = function(*args, **kwargs)
            record[key] = (perf_counter() - started) * 1000
            return result
        return call

    def load_bundle():
        nonlocal timed_bundle
        bundle = original_bundle()
        if timed_bundle is None:
            estimator = scorer.base_pipeline(bundle["model"])[-1]
            explainer = bundle["explainer"]
            estimator.predict_proba = timed("predict_proba_ms", estimator.predict_proba)
            explainer.shap_values = timed("shap_ms", explainer.shap_values)
            timed_bundle = bundle
        return bundle

    def decide(application):
        record.clear()
        deltas.clear()
        record["scoring_started_epoch_ms"] = time() * 1000
        result = original_decide(application)
        if result is not None and result.model_called:
            record.update(scoring_ms=result.latency_ms, decision=result.decision,
                          probability=result.probability, verification_required=result.verification_required)
        return result

    def end_session(self, *args, **kwargs):
        started = perf_counter()
        original_end(self, *args, **kwargs)
        if "scoring_ms" in record:
            record["audit_finished_epoch_ms"] = time() * 1000
            record["audit_end_session_ms"] = (perf_counter() - started) * 1000
            with trace.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record) + "\n")

    scorer.load_bundle = load_bundle
    scorer.score_row = timed("score_row_ms", original_score)
    scorer.decide = decide
    ChatLogger.end_session = end_session
    sys.argv = ["streamlit", "run", str(directory / "app/app.py"),
                "--server.address", "127.0.0.1", "--server.port", str(port), "--server.headless", "true"]
    cli.main()


def environment_for(database):
    env = dict(os.environ, OMP_NUM_THREADS="1", ABC_LOG_DB=str(database),
               ABC_PII_SALT="isolated-latency-profile", PYTHONIOENCODING="utf-8")
    env.pop("ADMIN_PASSWORD", None)
    return env


def summary(rows, metric):
    values = [row[metric] for row in rows]
    return dict(count=len(values), median_ms=round(statistics.median(values), 2),
                min_ms=round(min(values), 2), max_ms=round(max(values), 2),
                over_2000_ms=sum(value > 2000 for value in values))


def one_launch(directory, scratch, chrome, start_index, concurrent, trace_browser=False, limit=None):
    from time import monotonic, sleep
    from urllib.error import URLError
    from urllib.request import urlopen

    trace = scratch / "stages.jsonl"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    cmds = [sys.executable, "-B", __file__, "--serve", str(directory), str(port), str(trace)]
    if trace_browser:
        cmds.append("--trace-browser")
    suite = None
    with (scratch / "server.log").open("w", encoding="utf-8") as server_log, (
        scratch / "suite.log"
    ).open("w", encoding="utf-8") as suite_log:
        server = subprocess.Popen(cmds, cwd=directory, env=environment_for(scratch / "browser.db"),
                                  stdout=server_log, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 30
            while server.poll() is None and monotonic() < deadline:
                try:
                    with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as response:
                        if response.read().strip() == b"ok":
                            break
                except (URLError, TimeoutError):
                    sleep(0.1)
            else:
                raise RuntimeError((scratch / "server.log").read_text(encoding="utf-8", errors="replace"))

            if concurrent:
                suite_env = environment_for(scratch / "pytest.db")
                suite_env.pop("PYTHONPATH", None)
                suite = subprocess.Popen([sys.executable, "-B", "-m", "pytest", "-q", "--disable-warnings"],
                                         cwd=directory, env=suite_env, stdout=suite_log, stderr=subprocess.STDOUT)
            browser = run(port, chrome, during_suite=(lambda: suite.poll() is None) if suite else None,
                          start_index=start_index, trace=trace_browser, limit=limit)
            stages = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
            tracks = [None] * len(stages)
            deliveries = []
            watcher_calls = []
            if trace_browser:
                tracks = [json.loads(line) for line in trace.with_suffix(".deltas.jsonl").read_text(encoding="utf-8").splitlines()]
                deliveries = [json.loads(line) for line in trace.with_suffix(".delivery.jsonl").read_text(encoding="utf-8").splitlines()]
                watcher_path = trace.with_suffix(".watcher.jsonl")
                if watcher_path.exists():
                    watcher_calls = [json.loads(line) for line in watcher_path.read_text(encoding="utf-8").splitlines()]
                assert len(deliveries) == len(stages)
            assert len(stages) == len(browser["runs"]) == len(tracks)
            expected = {entry["case"]: entry for entry in BASELINE}
            for order, (row, stage, track) in enumerate(zip(browser["runs"], stages, tracks), 1):
                reference = expected[row["case"]]
                assert reference["decision"] == stage["decision"]
                assert math.isclose(reference["probability"], stage["probability"], rel_tol=0, abs_tol=1e-12)
                assert reference["verification_required"] == stage["verification_required"]
                for event in ("scoring_started", "audit_finished"):
                    epoch = stage.pop(f"{event}_epoch_ms")
                    if trace_browser:
                        stage[f"{event}_from_submit_ms"] = round(epoch - row["submit_epoch_ms"], 1)
                if track is not None:
                    submitted = row["submit_epoch_ms"]
                    row["server_deltas_from_submit_ms"] = [[round(t - submitted, 1), name] for t, name in track]
                    row["next_steps_delivery_queue_from_submit_ms"] = round(deliveries[order - 1] - submitted, 1)
                    row["module_watcher_intervals_from_submit_ms"] = [
                        [round(started - submitted, 1), round(duration, 1)]
                        for started, duration in watcher_calls
                        if started + duration >= submitted and started <= submitted + row["submit_to_result_ms"]
                    ]
                row.update(stage, submission_number=order)
            if suite:
                assert suite.wait(timeout=240) == 0
                browser["suite"] = (scratch / "suite.log").read_text(encoding="utf-8").strip().splitlines()[-1]
            return browser
        finally:
            if suite:
                stop_process(suite)
            stop_process(server)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--chrome", type=Path, default=Path("C:/Program Files/Google/Chrome/Application/chrome.exe"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-browser", action="store_true")
    parser.add_argument("--limit", type=int, choices=range(1, 7))
    parser.add_argument("--launches", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--serve", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve:
        directory, port, trace = args.serve
        serve(Path(directory), int(port), Path(trace), args.trace_browser)
        return
    if args.archive is None or args.output is None:
        parser.error("--archive and --output are required")
    evidence = {
        "verified_at": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
        "python": platform.python_version(), "omp_num_threads": 1,
        "watcher_override": os.environ.get("STREAMLIT_SERVER_FILE_WATCHER_TYPE"),
        "workspace_scorer_sha256": sha256((ROOT / "app/scorer.py").read_bytes()),
        "normal_workspace": [], "clean_extraction_with_pytest": [],
    }
    with TemporaryDirectory(prefix="ABC browser comparison ") as tmp:
        scratch = Path(tmp)
        for start_index in (0, 4, 2)[:args.launches]:
            for condition, concurrent in (("normal_workspace", False), ("clean_extraction_with_pytest", True)):
                launch = scratch / f"{condition}-{start_index}"
                launch.mkdir()
                directory = ROOT
                if concurrent:
                    directory = launch / "release"
                    evidence["archive_sha256"] = check_archive(args.archive.resolve(), directory)
                    evidence["extracted_scorer_sha256"] = sha256((directory / "app/scorer.py").read_bytes())
                    assert evidence["workspace_scorer_sha256"] == evidence["extracted_scorer_sha256"]
                print(f"Running {condition} at order {start_index}", flush=True)
                evidence[condition].append(one_launch(directory, launch, args.chrome, start_index, concurrent, args.trace_browser, args.limit))

    metrics = ("submit_to_result_ms", "scoring_ms", "score_row_ms", "predict_proba_ms",
               "shap_ms", "audit_end_session_ms")
    evidence["summaries"] = {}
    for condition in ("normal_workspace", "clean_extraction_with_pytest"):
        rows = [row for launch in evidence[condition] for row in launch["runs"]
                if row["suite_active_around_measurement"] is not False]
        groups = {"all": rows, "first": [r for r in rows if r["submission_number"] == 1],
                  "later": [r for r in rows if r["submission_number"] > 1]}
        evidence["summaries"][condition] = {
            group: {metric: summary(runs, metric) for metric in metrics}
            for group, runs in groups.items() if runs
        }
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(evidence, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
