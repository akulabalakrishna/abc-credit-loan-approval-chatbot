"""Repeat the three supplied website scenarios on a local Streamlit listener."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from real_cases import cases

VIEWPORTS = [(1440, 900), (390, 844)]
PROMPTS = (
    "What is your age", "Which vehicle model", "The lookup estimate",
    "How much will you pay", "What is your 6-digit", "Do you have any loan",
    "What is your employment", "What is your net monthly income",
)
TIMER = """
(button, verify) => button.addEventListener("click", () => {
    const started = performance.now();
    window.abcSubmitEpoch = performance.timeOrigin + started;
    function check(now) {
        const text = document.querySelector("main")?.innerText ?? "";
        const decision = text.includes("Your application meets the initial assessment.")
            || text.includes("We can’t approve this application right now.");
        if (decision && text.includes("Next steps")
            && text.includes("Further verification required") === verify) {
            window.abcResultMs = now - started;
        } else {
            requestAnimationFrame(check);
        }
    }
    requestAnimationFrame(check);
}, {capture: true, once: true})
"""


def run(port, chrome, repeats=1, during_suite=None, start_index=0, trace=False, limit=None, check_history=False):
    """Return masked measurements. A caller can verify test overlap at each Submit."""
    from playwright.sync_api import expect, sync_playwright

    supplied = cases()
    order = [(width, height, alias) for width, height in VIEWPORTS for alias in supplied]
    order = order[start_index:] + order[:start_index]
    if limit is not None:
        order = order[:limit]
    runs = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chrome), headless=True)
        version = browser.version
        for width, height, alias in order:
            answers = supplied[alias]
            for _ in range(repeats):
                page = browser.new_page(viewport={"width": width, "height": height})
                page.set_default_timeout(45_000)
                frames = []
                if trace:
                    from time import time

                    def watch(socket):
                        for name in ("framesent", "framereceived"):
                            socket.on(name, lambda message, direction=name: frames.append([time() * 1000, direction, len(message)]))

                    page.on("websocket", watch)
                page.goto(f"http://127.0.0.1:{port}")
                chat = page.get_by_test_id("stChatInput").locator("textarea")
                for i, answer in enumerate(answers):
                    expect(page.get_by_text(PROMPTS[i], exact=False)).to_be_visible(timeout=45_000)
                    if i == 4:
                        page.locator("input[type=password]").fill(answer)
                        page.get_by_role("button", name="Continue", exact=True).click()
                    else:
                        chat.fill(answer)
                        chat.press("Enter")
                expect(page.get_by_role("heading", name="Check your answers")).to_be_visible()
                verify = alias == "approve_with_verification"
                submit = page.get_by_role("button", name="Submit application", exact=True)
                submit.evaluate(TIMER, verify)
                overlap = during_suite() if during_suite else None
                submit.click()
                label = "Decline" if alias == "decline" else "Approve in principle"
                expect(page.get_by_text(label, exact=True)).to_be_visible()
                expect(page.get_by_text("Further verification required", exact=True)).to_have_count(int(verify))
                value = page.wait_for_function("window.abcResultMs > 0").json_value()
                assert value is True
                runs.append({
                    "case": alias, "viewport": f"{width}x{height}",
                    "submit_to_result_ms": round(page.evaluate("window.abcResultMs"), 1),
                    "suite_active_around_measurement": (
                        overlap and during_suite() if during_suite else None
                    ),
                })
                if trace:
                    started = page.evaluate("window.abcSubmitEpoch")
                    runs[-1]["submit_epoch_ms"] = started
                    runs[-1]["websocket_frames_from_submit_ms"] = [
                        [round(timestamp - started, 1), direction, size]
                        for timestamp, direction, size in frames if timestamp >= started - 1
                    ]
                if check_history:
                    history = page.get_by_text("Previous questions and answers", exact=True)
                    expect(history).to_be_visible()
                    expect(page.get_by_text(PROMPTS[3], exact=False)).not_to_be_visible()
                    history.click()
                    expect(page.get_by_text(PROMPTS[3], exact=False)).to_be_visible()
                    expect(page.get_by_text(answers[4][:4] + "**", exact=True)).to_be_visible()
                    assert answers[4] not in page.locator("main").inner_text()
                page.close()
        browser.close()
    return {"browser": f"Chrome {version}", "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--chrome", type=Path, default=Path("C:/Program Files/Google/Chrome/Application/chrome.exe"))
    parser.add_argument("--repeats", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.port, args.chrome, args.repeats)
    result["verified_at"] = datetime.now(timezone.utc).isoformat()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
