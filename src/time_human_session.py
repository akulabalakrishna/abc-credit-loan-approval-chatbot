"""Record one participant's local chatbot timing with a browser clock."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from real_cases import cases


TIMING_CONTROLS = r"""
(expected) => {
    const timing = window.abcTimingRun = {};
    const panel = document.createElement("div");
    panel.style = "position:fixed;inset:0;z-index:2147483647;background:#101b35;"
                + "display:grid;place-content:center;padding:18px;color:white;text-align:center";
    const button = document.createElement("button");
    button.style = "font:inherit;padding:12px 18px;cursor:pointer;color:#101b35;background:#fff;"
                 + "border:1px solid #6145aa;border-radius:8px";
    button.textContent = "Start reading the application";
    panel.append(button);
    document.body.append(panel);
    button.focus();

    button.addEventListener("click", () => {
        timing.started = performance.now();
        panel.style = "position:fixed;bottom:12px;left:12px;z-index:2147483647";
        button.textContent = "Finished reading the decision and next steps";
        panel.hidden = true;
        button.addEventListener("click", () => {
            if (timing.result !== undefined) {
                timing.finished = performance.now();
                button.disabled = true;
            }
        });
    }, {once: true});

    document.addEventListener("click", (event) => {
        const target = event.target.closest("button");
        if (target?.textContent.trim() !== "Submit application" || timing.started === undefined) return;
        if (timing.submitted !== undefined) return;
        timing.submitted = performance.now();
        function check(now) {
            const main = document.querySelector("main");
            const rendered = main?.innerText ?? "";
            const decision = expected === "decline"
                ? "We can’t approve this application right now."
                : "Your application meets the initial assessment.";
            const flagged = rendered.includes("Further verification required");
            if (rendered.includes(decision) && rendered.includes("Next steps")
                && flagged === (expected === "approve_with_verification")) {
                timing.result = now;
                panel.hidden = false;
            } else {
                requestAnimationFrame(check);
            }
        }
        requestAnimationFrame(check);
    }, {capture: true});
}
"""

FIELDS = (
    "Age", "Vehicle model", "Reconstructed vehicle price", "Reconstructed down payment",
    "Private pincode", "Active loan", "Employment code", "Monthly income",
)


def instrument(page, case):
    """Wait for the first question before showing the timing controls."""
    page.get_by_text("What is your age in years?", exact=True).wait_for(timeout=60_000)
    page.evaluate(TIMING_CONTROLS, case)


def read_observation(page, participant, case):
    """Export elapsed times and viewport without collecting applicant values."""
    page.wait_for_function("window.abcTimingRun?.finished !== undefined", timeout=900_000)
    sample = page.evaluate("""() => {
        const t = window.abcTimingRun;
        return {
            total_seconds: Math.round(t.finished - t.started) / 1000,
            submit_to_result_seconds: Math.round(t.result - t.submitted) / 1000,
            viewport: `${innerWidth}x${innerHeight}`,
        };
    }""")
    return {"participant": participant, "case": case, **sample}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant", required=True, help="Anonymous alias such as P01")
    parser.add_argument("--case", choices=("approve", "decline", "approve_with_verification"),
                        default="approve")
    parser.add_argument("--output", type=Path, required=True, help="New private JSON output file")
    parser.add_argument("--chrome", type=Path, default=Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
                        help="Path to the installed Chrome executable")
    parser.add_argument("--narrow", action="store_true", help="Use a 390 by 844 viewport")
    args = parser.parse_args()
    if not re.fullmatch(r"P[0-9]{2,4}", args.participant):
        parser.error("Use a participant alias such as P01")
    if args.output.exists():
        parser.error("Choose a new output file for each run")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        parser.error("Install Playwright in a separate timing environment as described in reports/user_timing.md")

    print("Private case card. Keep this terminal off any shared screen.")
    for field, answer in zip(FIELDS, cases()[args.case]):
        print(f"{field}: {answer}")
    print("Enter the supplied case in the browser, then click Finished after reading the result.", flush=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(args.chrome), headless=False)
        try:
            width, height = (390, 844) if args.narrow else (1440, 900)
            page = browser.new_page(viewport={"width": width, "height": height})
            page.goto("http://127.0.0.1:8501")
            instrument(page, args.case)
            sample = read_observation(page, args.participant, args.case)
        finally:
            browser.close()

    with args.output.open("x", encoding="utf-8") as output:
        json.dump(sample, output, indent=2)
        output.write("\n")
    print(f"Saved the timing observation to {args.output}")


if __name__ == "__main__":
    main()
