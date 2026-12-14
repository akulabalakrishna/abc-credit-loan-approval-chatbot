"""Admin page (read-only): recent sessions and summary statistics from the masked audit log.

Opened from the Streamlit sidebar of ``streamlit run app/app.py``. If ADMIN_PASSWORD is set, the page
asks for it first. Only masked data exists in the database, so nothing here can show raw PII.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP_DIR), str(APP_DIR.parent / "src")]

from auth import require_admin  # noqa: E402
from configuration import load_local_settings  # noqa: E402
from logger import DB_PATH, read_events, read_sessions  # noqa: E402
from storage import AuditUnavailable  # noqa: E402

st.set_page_config(page_title="ABC Credit admin", page_icon="📊", layout="wide")
st.title("Chatbot audit dashboard")

try:
    load_local_settings(st.secrets)
except AuditUnavailable as error:
    st.error(str(error))
    st.stop()

require_admin()

with st.expander("Saved internal model evaluation"):
    st.caption("Internal holdout · 21,682 rows · Saved 80%-fit LightGBM · Threshold 0.07")
    accuracy, recall, precision = st.columns(3)
    accuracy.metric("Accuracy", "77.0%")
    recall.metric("Declined recall", "61.1%")
    precision.metric("Declined precision", "13.3%")
    st.write("The website uses the frozen full-data model. Official holdout evaluation is pending.")

sessions = read_sessions(DB_PATH)
if sessions.empty:
    st.info(f"No sessions logged yet in {DB_PATH.name}. Complete an application on the main page first.")
    st.stop()

done = sessions[sessions.decision.notna()]
events = read_events(DB_PATH)
lat = done.scoring_latency_ms.dropna()
rates = done.decision.value_counts(normalize=True)

c = st.columns(6)
c[0].metric("Sessions", f"{len(sessions):,}")
c[1].metric("Completed", f"{len(done):,}", help="Sessions that reached a decision (incl. policy stops)")
c[2].metric("Approved", f"{100 * rates.get('approve', 0):.1f}%")
c[3].metric("Legacy decisions", int(done.decision.eq("review").sum()),
            help="Old audit rows created before the current binary decision contract.")
c[4].metric("Declined", f"{100 * rates.get('decline', 0):.1f}%")
c[5].metric("Avg completion", f"{done.total_seconds.mean():.0f} s" if len(done) else "–")

c = st.columns(4)
c[0].metric("Scoring p50", f"{np.percentile(lat, 50):.0f} ms" if len(lat) else "–")
c[1].metric("Scoring p95", f"{np.percentile(lat, 95):.0f} ms" if len(lat) else "–")
c[2].metric("Re-asks per session", f"{done.n_reasks.mean():.2f}" if len(done) else "–")
c[3].metric("Manual reviews requested", f"{int(sessions.manual_review_requested.sum()):,}")

st.subheader("Recent sessions (masked)")
recent = sessions.head(25).copy()
recent["model_input"] = recent.model_input_json.map(lambda value: json.loads(value) if isinstance(value, str) and value else {})
recent["pincode"] = recent.model_input.map(lambda m: m.get("Pincode"))
recent["LTV"] = recent.model_input.map(lambda m: m.get("LTV"))
st.dataframe(recent[["started_at", "decision", "source", "probability", "LTV", "pincode", "n_questions",
                     "n_reasks", "total_seconds", "scoring_latency_ms", "model_version"]],
             hide_index=True, width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Policy rules triggered")
    hits = [h["code"] for s in done.policy_hits_json.dropna() for h in json.loads(s)]
    st.dataframe(pd.Series(hits, name="count").value_counts().rename_axis("code").reset_index(), hide_index=True)
with c2:
    st.subheader("Questions that needed re-asking")
    if not events.empty:
        bad = events[events.valid == 0].question_id.value_counts().rename_axis("question").reset_index(name="re-asks")
        st.dataframe(bad, hide_index=True)
