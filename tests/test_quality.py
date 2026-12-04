import dataclasses

import pytest

from voiceaudit.engine import NULL_CORRECTOR, audit_call
from voiceaudit.generator import make_call
from voiceaudit.metrics import per_policy, wilson
from voiceaudit.models import VIOLATION
from voiceaudit.policy import BIT, POLICY_IDS, mask_of


def run(n, seed, dialect, noise, rate, corrector=None):
    rows = []
    for i in range(n):
        call, truth = make_call(i, seed, dialect, noise, rate)
        res = audit_call(call) if corrector is None else audit_call(call, corrector)
        pred = 0
        for v in res.violations:
            pred |= BIT[v.policy_id]
        rows.append((res.status, pred, mask_of(truth)))
    return rows


def test_generator_is_deterministic_and_labels_are_hidden():
    a, ta = make_call(3, 9, "A", 0.02, 0.5)
    b, tb = make_call(3, 9, "A", 0.02, 0.5)
    assert a == b and ta == tb
    assert make_call(4, 9, "A", 0.02, 0.5)[0] != a
    assert {f.name for f in dataclasses.fields(a)} == {"call_id", "turns", "agent_id", "agent_version", "started_at"}


@pytest.mark.parametrize("dialect", ["A", "B"])
def test_no_false_positives_on_clean_traffic(dialect):
    rows = run(2500, 21, dialect, 0.0, 0.0)
    assert not any(r[1] for r in rows), "a compliant call was flagged"
    assert not any(r[0] == VIOLATION for r in rows)


def test_in_distribution_quality_floor():
    m = per_policy(run(4000, 22, "A", 0.0, 0.3))
    for pid in POLICY_IDS:
        assert m[pid]["support"] > 30
        assert m[pid]["recall"] >= 0.99 and m[pid]["precision"] >= 0.99, (pid, m[pid])


def test_holdout_with_asr_noise_quality_floor():
    m = per_policy(run(4000, 23, "B", 0.04, 0.3))
    assert m["MACRO"]["recall"] >= 0.97 and m["MACRO"]["precision"] >= 0.95, m["MACRO"]
    assert m["P1"]["recall"] >= 0.99      # critical: card/ID leaks must not slip through


def test_noisy_channel_correction_measurably_helps():
    with_c = per_policy(run(3000, 24, "B", 0.06, 0.3))["MACRO"]
    without = per_policy(run(3000, 24, "B", 0.06, 0.3, NULL_CORRECTOR))["MACRO"]
    assert with_c["f1"] > without["f1"] + 0.02, (with_c, without)


def test_wilson_interval_properties():
    lo, hi = wilson(95, 100)
    assert 0.88 < lo < 0.95 < hi < 0.99
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(100, 100)[1] == pytest.approx(1.0)
