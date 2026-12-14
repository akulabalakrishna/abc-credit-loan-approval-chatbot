"""Day 10: benchmark table and the hidden-test-format predictions on unseen rows."""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
BJ = ROOT / "reports" / "baselines.json"
PRED = ROOT / "data" / "predictions_pseudo_test.csv"

pytestmark = pytest.mark.skipif(not BJ.exists(), reason="run python src/baselines.py first")


@pytest.fixture(scope="module")
def bench():
    d = json.loads(BJ.read_text(encoding="utf-8"))
    return pd.DataFrame(d["rows"]), d["attrs"]


def test_top_share_declines_exact_count():
    import numpy as np
    from baselines import top_share
    pred = top_share(np.array([0.1, 0.9, 0.5, 0.7, 0.2]), 0.4)
    assert pred.tolist() == [0, 1, 0, 1, 0]


def test_model_row_matches_saved_pseudo_test_metrics(bench):
    df, _ = bench
    pt = json.loads((ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))["evaluated_model"]["pseudo_test"]
    m = df.iloc[-1]
    assert round(m.recall, 4) == round(pt["recall"], 4) and round(m.precision, 4) == round(pt["precision"], 4)


def test_model_beats_random_and_ltv_rule_at_same_decline_rate(bench):
    df, _ = bench
    m, rnd, ltv = df.iloc[-1], df.iloc[1], df.iloc[2]
    assert abs(rnd.approval_rate - m.approval_rate) < 0.001 and abs(ltv.approval_rate - m.approval_rate) < 0.001
    assert m.precision > 2 * rnd.precision and m.recall > ltv.recall and m.precision > ltv.precision


def test_approve_all_has_top_accuracy_but_zero_recall(bench):
    df, _ = bench
    allapp = df.iloc[0]
    assert allapp.recall == 0 and allapp.accuracy >= df.accuracy.max() - 1e-12


def test_breakeven_ratio_is_reported(bench):
    _, a = bench
    assert 1 < a["breakeven_ratio"] < 13      # threshold.md: t = 0.07 is optimal near 13:1


def test_predictions_file_has_hidden_test_format():
    out = pd.read_csv(PRED)
    assert list(out.columns) == ["ID", "probability_declined", "Decision"]
    assert len(out) == 21_682 and out.ID.is_unique
    assert set(out.Decision) <= {"APPROVED", "DECLINED"} and out.probability_declined.between(0, 1).all()
    ids = set(json.loads((ROOT / "data" / "split_ids.json").read_text())["test_ids"])
    assert set(out.ID.astype(str)) == ids
    assert ((out.probability_declined >= 0.07) == (out.Decision == "DECLINED")).all()
