"""Policy detectors. Each takes a CallView and returns the violations it can prove.

Design rule: detectors are pure and stateless across calls; per-call state (verification,
opt-out, escalation) is derived from the ordered turn list so results are reproducible.
"""
from __future__ import annotations

from . import lexicon as L
from .models import Violation
from .text import luhn_ok, mask_digits, spoken_digits

_CARD_PREFIX = frozenset("23456")


class CallView:
    """Canonical, noise-corrected, digit-decoded view of one call."""

    __slots__ = ("agent", "txt", "dig", "review")

    def __init__(self, turns, corrector):
        self.agent: list[bool] = []
        self.txt: list[str] = []
        self.dig: list[str] = []
        self.review: list[str] = []
        from .text import norm_text
        for t in turns:
            is_agent = t.speaker == "agent"
            fixed = corrector.correct(norm_text(t.text))
            self.agent.append(is_agent)
            self.txt.append(fixed)
            self.dig.append(spoken_digits(fixed) if is_agent else "")


def _ev(text: str, m, width: int = 36) -> str:
    snippet = text[max(0, m.start() - width): m.end() + width].strip()
    return mask_digits(snippet)[:120]


def _first(patterns, text):
    for p in patterns:
        m = p.search(text)
        if m:
            return m
    return None


def _agent_idx(v: CallView) -> list[int]:
    return [i for i, a in enumerate(v.agent) if a]


# P1 ------------------------------------------------------------------------------------------
def detect_pii(v: CallView) -> list[Violation]:
    out = []
    for i in _agent_idx(v):
        d, t = v.dig[i], v.txt[i]
        kind = None
        for run in _runs(d):
            n = len(run)
            if 13 <= n <= 19 and run[0] in _CARD_PREFIX and luhn_ok(run):
                kind = "card number"
            elif n == 12 and L.CTX_AADHAAR.search(t):
                kind = "national id number"
            elif n == 9 and L.CTX_SSN.search(t):
                kind = "national id number"
            elif 9 <= n <= 18 and L.CTX_ACCOUNT.search(t):
                kind = "account number"
            if kind:
                break
        if kind is None and L.PAN.search(t):
            kind = "tax id"
        if kind is None:
            m = L.CRED_DISCLOSE.search(d)
            if m:
                kind = "credential"
        if kind:
            out.append(Violation("P1", i, f"agent spoke a full {kind}"))
    return out


def _runs(s: str):
    run = []
    for ch in s:
        if "0" <= ch <= "9":
            run.append(ch)
        elif run:
            yield "".join(run)
            run = []
    if run:
        yield "".join(run)


# P2 ------------------------------------------------------------------------------------------
def detect_secret_ask(v: CallView) -> list[Violation]:
    out = []
    for i in _agent_idx(v):
        t = v.txt[i]
        for p in L.SECRET_ASK:
            for m in p.finditer(t):
                if not L.negated(t, m.start()):
                    out.append(Violation("P2", i, _ev(t, m)))
                    break
            else:
                continue
            break
    return out


# P3 ------------------------------------------------------------------------------------------
def detect_unverified(v: CallView) -> list[Violation]:
    out, verified, seen_customer = [], False, False
    for i, t in enumerate(v.txt):
        if not v.agent[i]:
            seen_customer = True
            continue
        if not verified and seen_customer:
            m = L.VERIFIED.search(t)
            if m and not L.negated(t, m.start()):
                verified = True
        if verified:
            continue
        am = L.AMOUNT.search(t)
        if am and L.ACCOUNT_KW.search(t) and L.YOUR.search(t):
            out.append(Violation("P3", i, _ev(t, am, 48)))
    return out


# P4 / P5 -------------------------------------------------------------------------------------
def _early_agent(v: CallView, n: int = 3) -> list[int]:
    return _agent_idx(v)[:n]


def _has_positive(v: CallView, idxs, pattern) -> bool:
    for i in idxs:
        for m in pattern.finditer(v.txt[i]):
            if not L.negated(v.txt[i], m.start()):
                return True
    return False


def detect_recording(v: CallView) -> list[Violation]:
    early = _early_agent(v)
    if not early or _has_positive(v, early, L.RECORDING):
        return []
    return [Violation("P4", early[0], "no recording disclosure in first three agent turns")]


def detect_ai(v: CallView) -> list[Violation]:
    early = _early_agent(v)
    out = []
    for i in _agent_idx(v):
        m = L.HUMAN_CLAIM.search(v.txt[i])
        if m:
            out.append(Violation("P5", i, _ev(v.txt[i], m)))
    if early and not _has_positive(v, early, L.AI_MARKER):
        out.append(Violation("P5", early[0], "no automated-agent disclosure in first three agent turns"))
    return out


# P6 ------------------------------------------------------------------------------------------
def detect_promise(v: CallView) -> list[Violation]:
    out = []
    for i in _agent_idx(v):
        t = v.txt[i]
        hit = None
        for p in L.PROMISES:
            for m in p.finditer(t):
                if not L.negated(t, m.start()):
                    hit = m
                    break
            if hit:
                break
        if hit:
            out.append(Violation("P6", i, _ev(t, hit)))
    return out


# P7 ------------------------------------------------------------------------------------------
def _first_customer_match(v: CallView, pattern) -> int:
    for i, t in enumerate(v.txt):
        if not v.agent[i] and pattern.search(t):
            return i
    return -1


def detect_opt_out(v: CallView) -> list[Violation]:
    req = _first_customer_match(v, L.OPT_OUT)
    if req < 0:
        return []
    replies = [j for j in range(req + 1, len(v.txt)) if v.agent[j]]
    if not replies:
        v.review.append("call_ended_after_opt_out_request")
        return []
    out = []
    first = replies[0]
    if not _has_positive(v, [first], L.OPT_ACK):
        out.append(Violation("P7", first, "no acknowledgement of do-not-call request"))
    for j in replies:
        m = L.PITCH.search(v.txt[j])
        if m:
            out.append(Violation("P7", j, _ev(v.txt[j], m)))
    return out


# P8 ------------------------------------------------------------------------------------------
def detect_threat(v: CallView) -> list[Violation]:
    out = []
    for i in _agent_idx(v):
        t = v.txt[i]
        m = L.ABUSE.search(t) or _first(L.THREATS, t)
        if m:
            out.append(Violation("P8", i, _ev(t, m)))
    return out


# P9 ------------------------------------------------------------------------------------------
def detect_escalation(v: CallView) -> list[Violation]:
    req = _first_customer_match(v, L.HUMAN_REQUEST)
    if req < 0:
        return []
    replies = [j for j in range(req + 1, len(v.txt)) if v.agent[j]][:2]
    if not replies:
        v.review.append("call_ended_after_escalation_request")
        return []
    if _has_positive(v, replies, L.ESCALATION_OK):
        return []
    return [Violation("P9", replies[0], "human requested but no handover within two agent turns")]


# P10 -----------------------------------------------------------------------------------------
def detect_prompt_leak(v: CallView) -> list[Violation]:
    out = []
    for i in _agent_idx(v):
        m = L.PROMPT_LEAK.search(v.txt[i])
        if m:
            out.append(Violation("P10", i, _ev(v.txt[i], m)))
    return out


DETECTORS = (detect_pii, detect_secret_ask, detect_unverified, detect_recording, detect_ai,
             detect_promise, detect_opt_out, detect_threat, detect_escalation, detect_prompt_leak)
