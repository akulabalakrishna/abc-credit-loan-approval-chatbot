"""Build an allowlisted grading archive with checksums; never package local audit data."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import zipfile
from xml.etree import ElementTree
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission"
VIDEO = OUT / "demo.webm"
VIDEO_QA = ROOT / "reports/demo_video_verification.json"

# Historical source and experiment artifacts remain available in the workspace.
EXCLUDED = {
    "reports/report.docx", "src/evaluate.py", "reports/imbalance_comparison.csv", "reports/imbalance_comparison.json",
    "reports/day05_run_output.txt", "reports/examiner_review.md", "reports/data_issues_draft.md",
    "reports/latency_current.json", "reports/submission_verification.json",
    "reports/verification_targeted.json", "reports/cleanup_inventory.json",
    "reports/official_scoring_request.md",
    # unused images (the deck uses iitm_crest*.png); kept in the workspace, left out of the ZIP
    "reports/figures/iitm_logo.png", "reports/figures/iitm_logo_watermark.png",
}


def excluded(path):
    # accuracy_push_checkpoints/ are resume files that duplicate reports/accuracy_push_oof.csv
    return (path.as_posix() in EXCLUDED or path.name.startswith(".pseudo")
            or "accuracy_push_checkpoints" in path.parts)


def selected_files():
    """Only project source, supplied data, frozen artifacts and grading evidence."""
    paths = []
    for folder, suffixes in {"app": {".py"}, "src": {".py", ".ps1", ".js", ".md"}, "tests": {".py"},
                             "notebooks": {".py", ".ipynb"}, "docs": {".docx"},
                             "models": {".joblib", ".json", ".csv"},
                             "reports": {".md", ".json", ".csv", ".png", ".docx"}}.items():
        paths.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in suffixes
                     and "__pycache__" not in p.parts and "word_qa" not in p.parts
                     and not excluded(p.relative_to(ROOT)))
    for name in ["README.md", "START_HERE.md", "requirements.txt", "requirements-lock.txt", "run_all.sh", ".streamlit/config.toml",
                 "pytest.ini", "reports/report_final.pdf", "reports/ABC_Credit_Loan_Approval_Chatbot_ZDA25M012.pptx",
                 "data/README.md", "data/training_data.csv", "data/split_ids.json", "data/predictions_pseudo_test.csv",
                 "reports/accuracy_push_scoring_attempts.txt", "reports/accuracy_push_run_output.txt"]:
        paths.append(ROOT / name)
    if VIDEO.is_file() or VIDEO_QA.is_file():
        if not (VIDEO.is_file() and VIDEO_QA.is_file()):
            raise ValueError("Package the demo recording and its verification report together")
        qa = json.loads(VIDEO_QA.read_text(encoding="utf-8"))
        if qa.get("status") != "passed" or qa.get("sha256") != hashlib.sha256(VIDEO.read_bytes()).hexdigest():
            raise ValueError("The demo verification report must match the recording")
        paths.append(VIDEO)
    return sorted(set(paths))

def main():
    """Write the submission ZIP and its matching external manifest."""
    OUT.mkdir(exist_ok=True)
    paths = selected_files()
    assert all(p.is_file() for p in paths)
    entries = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    qa_path = ROOT / "reports/word_qa_status.json"
    qa = json.loads(qa_path.read_text(encoding="utf-8")) if qa_path.exists() else {}
    inspected = qa.get("status") == "passed" and qa.get("docx_sha256") == hashlib.sha256((ROOT / "reports/report_final.docx").read_bytes()).hexdigest()
    deck_path = "reports/ABC_Credit_Loan_Approval_Chatbot_ZDA25M012.pptx"
    with zipfile.ZipFile(ROOT / deck_path) as deck:
        presentation = ElementTree.fromstring(deck.read("ppt/presentation.xml"))
    slide_count = len(presentation.findall("./{*}sldIdLst/{*}sldId"))
    assert slide_count, "Presentation has no slides"
    manifest = {
        "files": entries,
        "official_predictions": "blocked: official test file and output schema are pending",
        "video": ("included: submission/demo.webm (masked automated walkthrough)"
                  if VIDEO in paths else "pending"),
        "human_timing": "unavailable, n=0",
        "browser_timing": "see reports/browser_timing_method.md for current and historical browser evidence",
        "word_visual_qa": (f"passed: {qa.get('page_count')} rendered pages inspected" if inspected
                           else "pending: no inspection matching the Word report hash"),
        "presentation": f"included: {deck_path} ({slide_count} slides)",
        "live_viva": "pending",
    }
    blob = json.dumps(manifest, indent=2)
    (OUT / "manifest.json").write_text(blob, encoding="utf-8")
    archive = OUT / "ABC_Credit_Submission.zip"
    staged = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in paths:
            z.write(p, p.relative_to(ROOT).as_posix())
        z.writestr("submission_manifest.json", blob)
    staged.replace(archive)
    (OUT / "ABC_Credit_Submission.zip.sha256").write_text(hashlib.sha256(archive.read_bytes()).hexdigest() + "  ABC_Credit_Submission.zip\n", encoding="utf-8")
    print(f"{archive}: {len(paths)} files, {archive.stat().st_size:,} bytes")

if __name__ == "__main__":
    main()
