"""Local website checks with supplied records and injected storage faults."""
import sqlite3
import pytest
from dialogue import Dialogue
from logger import ChatLogger,read_sessions,read_events
from storage import AuditUnavailable
from real_cases import cases,ROOT
from scenarios import enter_answer

def complete(log,name='approve'):
    d=Dialogue(logger=log)
    for a in cases()[name]:d.answer(a)
    return d

def test_verification_is_separate():
    d=complete(ChatLogger(__import__('tempfile').mktemp(suffix='.db')),'approve_with_verification')
    r=d.submit()
    assert r.decision=='approve' and r.verification_required
    assert r.decision_contract=='binary-v2' and r.verification_reasons

def test_failed_answer_retries_without_duplicate_event(tmp_path,monkeypatch):
    log=ChatLogger(tmp_path/'audit.db');d=Dialogue(logger=log)
    real_write=log._write
    def ambiguous_write(sql,params):
        real_write(sql,params)
        raise AuditUnavailable('Lost acknowledgment')
    monkeypatch.setattr(log,'_write',ambiguous_write)
    with pytest.raises(AuditUnavailable):d.answer(cases()['approve'][0])
    assert d.step=='age' and not d.answers and d.pending
    monkeypatch.setattr(log,'_write',real_write)
    d.retry_audit()
    assert d.step=='vehicle' and len(read_events(log.db_path))==1

def test_failed_completion_is_withheld(tmp_path,monkeypatch):
    log=ChatLogger(tmp_path/'audit.db');d=complete(log)
    real_write=log._write
    def fail(*args):raise AuditUnavailable('Storage down')
    monkeypatch.setattr(log,'_write',fail)
    with pytest.raises(AuditUnavailable):d.submit()
    assert d.state=='summary' and d.result is None and d.pending
    monkeypatch.setattr(log,'_write',real_write);d.retry_audit()
    assert d.state=='done' and d.result.decision=='approve'

def test_restart_persistence_and_session_isolation(tmp_path):
    path=tmp_path/'audit.db';log=ChatLogger(path)
    first=complete(log);second=complete(log,'decline')
    first.submit();second.submit()
    fresh=ChatLogger(path);sessions=read_sessions(path)
    assert set(sessions.decision)=={'approve','decline'}
    assert first.session_id!=second.session_id
    assert len(read_events(path).session_id.unique())==2

def test_admin_denies_missing_and_wrong_password(monkeypatch):
    from streamlit.testing.v1 import AppTest
    p=str(ROOT/'app/pages/1_Admin.py')
    monkeypatch.delenv('ADMIN_PASSWORD',raising=False)
    at=AppTest.from_file(p).run()
    assert at.error and not at.dataframe
    monkeypatch.setenv('ADMIN_PASSWORD','test-only-admin-secret')
    at=AppTest.from_file(p).run()
    at.text_input(key='admin_pw').set_value('incorrect')
    at.button[0].click().run()
    assert at.error and not at.dataframe
    # A restarted application can leave a session without a scored input.
    complete(ChatLogger()).submit()
    Dialogue(logger=ChatLogger())
    at.text_input(key='admin_pw').set_value('test-only-admin-secret')
    at.button[0].click().run()
    assert not at.exception and at.session_state['admin_authenticated']
    assert at.dataframe

def test_direct_admin_loads_password_from_streamlit_secrets(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ADMIN_PASSWORD", "")
    at = AppTest.from_file(str(ROOT / "app/pages/1_Admin.py"))
    at.secrets["ADMIN_PASSWORD"] = "test-only-admin-secret"
    at.run()

    assert not at.exception
    assert not at.error
    assert at.text_input(key="admin_pw").label == "Admin password"
    assert at.button[0].label == "Sign in"
    assert not at.dataframe


def test_two_browser_sessions_remain_isolated():
    from streamlit.testing.v1 import AppTest
    first=AppTest.from_file(str(ROOT/'app/app.py'),default_timeout=120).run()
    second=AppTest.from_file(str(ROOT/'app/app.py'),default_timeout=120).run()
    for answer in cases()['approve']:enter_answer(first, answer)
    assert second.session_state['dialogue'].answers=={}
    assert first.session_state['dialogue'].session_id!=second.session_state['dialogue'].session_id
    for answer in cases()['decline']:enter_answer(second, answer)
    first.button(key='submit').click().run();second.button(key='submit').click().run()
    assert first.session_state['dialogue'].result.decision=='approve'
    assert second.session_state['dialogue'].result.decision=='decline'
