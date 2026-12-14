"""ABC Credit two-wheeler loan chatbot (Streamlit UI layer only).

Run from the project root:
    streamlit run app/app.py

This file only renders the conversation and the result. It contains no thresholds and never calls
the model: answers go to ``dialogue.Dialogue`` and the decision comes from ``scorer.decide`` (policy
rules + saved model).
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(APP_DIR), str(APP_DIR.parent / "src")]

import scorer  # noqa: E402
from dialogue import Dialogue  # noqa: E402
from logger import ChatLogger
from pii import mask_pincode, scrub
from storage import AuditUnavailable
from configuration import load_local_settings

st.set_page_config(page_title="ABC Credit loan assistant", page_icon=":material/two_wheeler:", layout="centered")


@st.cache_resource(show_spinner="Loading the credit model...")
def warm_up() -> dict:
    """Load model, metadata, lookups and SHAP explainer once per server process."""
    return scorer.load_bundle()


@st.cache_resource
def audit_log() -> ChatLogger:
    """One SQLite audit logger per server process (logs/chatbot.db, PII masked)."""
    return ChatLogger()


warm_up()
try:
    load_local_settings(st.secrets)
    log = audit_log()
    if "dialogue" not in st.session_state:
        st.session_state.dialogue = Dialogue(logger=log)
except AuditUnavailable as error:
    st.error(str(error))
    if st.button("Retry audit connection"): st.rerun()
    st.stop()
except Exception:
    st.error("Audit service unavailable. Configuration or connection must be restored before continuing.")
    if st.button("Retry audit connection"): st.rerun()
    st.stop()
d: Dialogue = st.session_state.dialogue
def perform(action, *args):
    try: return action(*args)
    except AuditUnavailable: st.rerun()

if getattr(d,'pending',None):
    st.error("Audit storage is unavailable. Your application is paused; completion has not been confirmed.")
    st.caption("Keep this browser open. Refreshing or closing it may lose unsaved session state.")
    if st.button("Retry saving",key="retry_audit"):
        perform(d.retry_audit)
        st.rerun()
    st.stop()

with st.sidebar:
    st.subheader("ABC Credit")
    st.caption("Two-wheeler finance")
    st.caption("Application details and audit records stay on this computer.")

st.title("Two-wheeler loan assistant")
st.caption("Academic demonstration · Target completion time: 2 minutes")
# The native progress widget uses the primary button color by default.
st.html("<style>[data-testid='stProgress'] [role='progressbar'] > div > div "
        "{ background-color: #0F766E !important; }</style>")

if d.state == "asking":
    n, total = d.progress()
    st.progress((n - 1) / total, text=f"Question {n} of {total}")
elif d.state == "summary":
    st.progress(1.0, text="Ready to submit")

if d.state == "asking" and not d.answers:
    st.write("Answer a few questions for an in-principle loan decision.")
    st.caption("By continuing, you agree to the use of your answers for this assessment. "
               "The audit log stores masked identifiers.")

if len(d.messages) > 3:
    history = d.messages[2:-1] if d.state == "asking" else d.messages[2:]
    with st.expander("Previous questions and answers"):
        for role, message in history:
            with st.chat_message(role):
                st.markdown(scrub(message, pincodes=False))


def render_result(r) -> None:
    """Result screen for Approve and Decline (wording only; the decision is already made)."""
    if r.verification_required:
        st.warning("\n\n".join(r.verification_reasons),
                   title="Further verification required", icon=":material/fact_check:")
    if r.decision == "approve":
        st.success("Your application meets the initial assessment.",
                   title="Approve in principle", icon=":material/check_circle:")
        st.markdown("**Why:**\n" + "\n".join(f"- {x}" for x in r.reasons_customer))
        st.markdown("**Next steps**\n"
                    "Keep your identity/address proof, income evidence and final dealer quotation ready for "
                    "verification through ABC Credit's official channel. This in-principle result is subject "
                    "to those checks. This demo does not upload documents, sign agreements or disburse funds. "
                    "Use Restart application if you need to correct an answer.")
    else:
        st.error("We can’t approve this application right now.",
                 title="Decline", icon=":material/cancel:")
        st.markdown("**Main reasons:**\n" + "\n".join(f"- {x}" for x in r.reasons_customer))
        if r.source != "policy":
            st.markdown("**What could improve the outcome:**\n"
                        "- A larger down payment, so the loan is a smaller share of the price.\n"
                        "- A lower-priced model or variant.\n"
                        "- Check your answers and restart to correct any mistakes. Changes do not guarantee approval.")
        st.markdown("**Next steps:** Check the reasons above. You can restart to correct an answer or record "
                    "a manual-review request below; neither action guarantees a different decision.")
        if st.button("Request a manual review", key="manual_review"):
            perform(d.request_manual_review)
            st.session_state.manual_review_requested = True
        if st.session_state.get("manual_review_requested"):
            st.info("Your manual-review request has been recorded in the audit log. This demo does not arrange a callback.")


def submit_application():
    try:
        d.submit()
    except AuditUnavailable:
        # The main run displays the paused state and a retry action.
        return


if d.state == "asking":
    with st.container(border=True):
        st.markdown(scrub(d.messages[-1][1], pincodes=False))
        options = d.options()
        if options:
            with st.container(horizontal=True):
                for index, option in enumerate(options):
                    if st.button(option, key=f"opt_{d.step}_{index}"):
                        perform(d.answer, option)
                        st.rerun()
        if d.step == "pincode":
            with st.form("pincode_answer", clear_on_submit=True):
                answer = st.text_input("Residential pincode", type="password", key="private_pincode")
                if st.form_submit_button("Continue", type="primary"):
                    perform(d.answer, answer)
                    st.rerun()
    if d.step != "pincode":
        answer = st.chat_input("Type your answer")
        if answer:
            perform(d.answer, answer)
            st.rerun()

elif d.state == "summary":
    st.subheader("Check your answers")
    with st.container(border=True):
        for field_name, label, value in d.summary():
            display_value = mask_pincode(value) if field_name == "pincode" else value
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{label}** · {display_value}", width="stretch")
                if field_name != "loan" and st.button(f"Edit {label.lower()}", key=f"edit_{field_name}"):
                    d.edit(field_name)
                    st.rerun()
    st.button("Submit application", key="submit", type="primary", width="stretch",
              on_click=submit_application)

else:                                            # 'done' or 'stopped'
    render_result(d.result)
    if d.result.decision != "decline" or st.session_state.get("manual_review_requested"):
        st.divider()
        if d.contact_saved:
            st.success("Details saved as one-way hashes for audit only; they cannot be used to contact you.")
        else:
            with st.form("contact"):
                st.markdown("**Optional audit identifiers** (optional; stored only as one-way codes)")
                name = st.text_input("Full name", key="contact_name")
                phone = st.text_input("Mobile number", key="contact_phone")
                email = st.text_input("Email (optional)", key="contact_email")
                if st.form_submit_button("Save contact details"):
                    errs = perform(d.save_contact,name,phone,email)
                    for e in errs:
                        st.error(e)
                    if not errs:
                        st.rerun()

if st.button("Restart application", key="restart"):
    try:
        new_dialogue = Dialogue(logger=log)
    except AuditUnavailable as error:
        st.error(str(error))
    else:
        st.session_state.dialogue = new_dialogue
        for key in ("manual_review_requested", "contact_name", "contact_phone", "contact_email"):
            st.session_state.pop(key, None)
        st.rerun()
