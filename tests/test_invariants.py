import copy
import random
import string

import pytest

from helpers import raw
from voiceaudit.engine import audit_call, audit_many, audit_raw, digest
from voiceaudit.generator import make_call
from voiceaudit.lexicon import VOCAB
from voiceaudit.models import ERROR, MAX_TURNS, PASS, REVIEW, VIOLATION, Call
from voiceaudit.text import mask_digits


@pytest.fixture(scope="module")
def dicts():
    return [make_call(i, 5, "A" if i % 2 else "B", 0.03, 0.25)[0].to_dict() for i in range(1500)]


def test_conservation_and_order(dicts):
    out = audit_many(dicts)
    assert [r.call_id for r in out] == [d["call_id"] for d in dicts]


def test_determinism(dicts):
    assert digest(audit_many(dicts)) == digest(audit_many(dicts))


def test_parallel_equals_sequential(dicts):
    assert digest(audit_many(dicts, workers=2, chunk_size=400)) == digest(audit_many(dicts))


def test_order_independence(dicts):
    base = {r.call_id: r for r in audit_many(dicts)}
    shuffled = dicts[:]
    random.Random(1).shuffle(shuffled)
    assert all(base[r.call_id] == r for r in audit_many(shuffled))


def test_input_is_never_mutated(dicts):
    snapshot = copy.deepcopy(dicts[:200])
    audit_many(dicts[:200])
    assert dicts[:200] == snapshot


@pytest.mark.parametrize("payload", [None, 7, "x", [], {}, {"call_id": "x"}, {"call_id": "x", "turns": 3},
                                     {"call_id": "", "turns": []}, {"call_id": "x", "turns": [None]},
                                     {"call_id": "x", "turns": [{"speaker": "bot", "text": "hi"}]},
                                     {"call_id": "x", "turns": [{"speaker": "agent", "text": 1}]},
                                     {"call_id": "x", "turns": [{"speaker": "agent", "text": "a", "t": True}]}])
def test_fail_closed_on_malformed(payload):
    r = audit_raw(payload)
    assert r.status == ERROR and r.error


def test_empty_and_no_agent_calls_go_to_review_not_pass():
    assert audit_raw({"call_id": "e", "turns": []}).status == REVIEW
    r = audit_raw({"call_id": "c", "turns": [{"speaker": "customer", "text": "hello?"}]})
    assert r.status == REVIEW and "no_agent_turns" in r.review_reasons


def test_adversarial_size_is_bounded_and_flagged():
    import time
    big = {"call_id": "big", "turns": [{"speaker": "agent", "text": "word " * 200_000}] * (MAX_TURNS + 50)}
    t0 = time.perf_counter()
    r = audit_raw(big)
    assert time.perf_counter() - t0 < 2.0
    assert "truncated_turns" in r.review_reasons and "truncated_text" in r.review_reasons


def test_violation_hidden_in_truncated_tail_is_still_surfaced_as_review():
    turns = [{"speaker": "agent", "text": "Hello, I am an AI assistant. Recorded call."}] + \
            [{"speaker": "customer", "text": "ok"}] * MAX_TURNS
    assert audit_raw({"call_id": "t", "turns": turns}).status == REVIEW


def test_evidence_never_contains_digits(dicts):
    for r in audit_many(dicts):
        for v in r.violations:
            assert mask_digits(v.evidence) == v.evidence
    secret = raw(("agent", "Your OTP is four eight two one nine three and your account number is 123456789012."))
    for v in audit_raw(secret).violations:
        assert "4821" not in v.evidence and "123456" not in v.evidence


def test_monotonicity_appending_closing_turn_keeps_violations(dicts):
    closing = {"speaker": "agent", "text": "Thank you for your time, goodbye."}
    for d in dicts[:400]:
        before = audit_raw(d).policy_ids
        after = audit_raw(dict(d, turns=d["turns"] + [closing])).policy_ids
        assert before <= after


def test_idempotent_on_call_objects():
    call = Call.from_dict(raw(("agent", "I guarantee returns.")))
    assert audit_call(call) == audit_call(call)


def test_fuzz_never_raises_and_never_returns_unknown_status():
    rng = random.Random(99)
    words = sorted(VOCAB) + list(string.ascii_lowercase) + ["\u0000", "\U0001F600", "\u202e", "4111", "oh", "double"]
    for i in range(1500):
        turns = [{"speaker": rng.choice(("agent", "customer")),
                  "text": " ".join(rng.choice(words) for _ in range(rng.randrange(0, 40)))}
                 for _ in range(rng.randrange(0, 12))]
        r = audit_raw({"call_id": f"f{i}", "turns": turns})
        assert r.status in (PASS, VIOLATION, REVIEW) and r.error is None
        assert (r.status == VIOLATION) == bool(r.violations)
