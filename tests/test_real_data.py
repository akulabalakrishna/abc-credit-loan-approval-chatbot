"""Integration checks load applicant values privately from the supplied CSV."""
import json
from pathlib import Path
import pandas as pd
import pytest
from real_cases import cases, ROOT
from dialogue import Dialogue
from scenarios import enter_answer
import scorer
from predict import predict_frame, load_model

@pytest.mark.parametrize('name', ['approve','decline','approve_with_verification'])
def test_real_dialogue(name):
    d=Dialogue()
    for answer in cases()[name]: d.answer(answer)
    assert d.state=='summary'
    before=dict(d.answers)
    d.edit('price'); d.answer(str(before['price']))
    assert d.state=='summary' and d.answers['down_payment']==before['down_payment']
    assert d.submit().decision==('approve' if name=='approve_with_verification' else name)

def test_real_predictions():
    raw=pd.read_csv(ROOT/'data/training_data.csv',dtype=str).head(20)
    model,meta=load_model()
    out,summary=predict_frame(raw,model,meta)
    assert out.ID.tolist()==raw.ID.tolist()
    assert summary['rows_scored_with_fallback']==0
    assert out.probability_declined.between(0,1).all()

def test_real_logging_masks_pincode(tmp_path):
    from logger import ChatLogger
    import sqlite3
    log=ChatLogger(tmp_path/'audit.db');d=Dialogue(logger=log)
    answers=cases()['approve']
    for answer in answers:d.answer(answer)
    d.submit()
    with sqlite3.connect(log.db_path) as con:
        blob=str(con.execute('select * from sessions').fetchall())+str(con.execute('select * from events').fetchall())
    assert answers[4] not in blob and answers[4][:4]+'**' in blob

def test_real_ui_journeys():
    from streamlit.testing.v1 import AppTest
    for name,answers in cases().items():
        at=AppTest.from_file(str(ROOT/'app/app.py'),default_timeout=120).run()
        for answer in answers:enter_answer(at, answer)
        shown=' '.join(x.value for x in at.markdown)
        assert answers[4] not in shown
        at.button(key='submit').click().run()
        assert not at.exception and at.session_state['dialogue'].result.decision==('approve' if name=='approve_with_verification' else name)


def test_chat_history_masks_only_identifier_answers():
    d=Dialogue()
    answers=cases()['decline']
    for answer in answers: d.answer(answer)
    user_messages=[text for role,text in d.messages if role=='user']
    assert answers[4] not in user_messages
    assert answers[2] in user_messages and answers[3] in user_messages


def test_genuine_out_of_policy_age_stops_before_scoring():
    applicants = pd.read_csv(ROOT / "data/training_data.csv", usecols=["Age", "Decision"])
    ages = pd.to_numeric(applicants.loc[applicants.Decision.isin(["APPROVED", "DECLINED"]), "Age"],
                         errors="coerce")
    age = ages[ages.gt(60)].iloc[0]
    dialogue = Dialogue()
    dialogue.answer(str(int(age)))
    assert dialogue.state == "stopped"
    assert dialogue.result.decision == "decline"
    assert dialogue.result.source == "policy"
    assert dialogue.result.probability is None
