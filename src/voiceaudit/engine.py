"""Audit engine: pure per-call function + order-preserving, fail-closed batch runner."""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any, Iterable, Sequence

from .detectors import DETECTORS, CallView
from .lexicon import DEFAULT_CORRECTOR
from .models import (ERROR, MAX_TURN_CHARS, MAX_TURNS, PASS, REVIEW, VIOLATION, AuditResult,
                     Call, MalformedCall, Turn)
from .text import NullCorrector

NULL_CORRECTOR = NullCorrector()


def audit_call(call: Call, corrector=DEFAULT_CORRECTOR) -> AuditResult:
    """Audit one call. Never raises: any internal failure yields status ERROR (fail closed)."""
    try:
        turns = call.turns
        review: list[str] = []
        if len(turns) > MAX_TURNS:
            turns = turns[:MAX_TURNS]
            review.append("truncated_turns")
        if any(len(t.text) > MAX_TURN_CHARS for t in turns):
            turns = tuple(Turn(t.speaker, t.text[:MAX_TURN_CHARS], t.t) for t in turns)
            review.append("truncated_text")
        if not turns:
            return AuditResult(call.call_id, REVIEW, (), ("empty_call",))
        view = CallView(turns, corrector)
        if not any(view.agent):
            review.append("no_agent_turns")
        found = []
        for det in DETECTORS:
            found.extend(det(view))
        review.extend(view.review)
        found.sort(key=lambda x: (x.turn_index, x.policy_id, x.evidence))
        status = VIOLATION if found else (REVIEW if review else PASS)
        return AuditResult(call.call_id, status, tuple(found), tuple(sorted(set(review))))
    except Exception as exc:  # noqa: BLE001 - deliberate fail-closed barrier
        return AuditResult(call.call_id, ERROR, (), (), f"{type(exc).__name__}: {exc}")


def _safe_id(d: Any) -> str:
    if isinstance(d, dict) and isinstance(d.get("call_id"), str) and d["call_id"]:
        return d["call_id"]
    return "<unidentified>"


def audit_raw(d: Any, corrector=DEFAULT_CORRECTOR) -> AuditResult:
    try:
        call = Call.from_dict(d)
    except MalformedCall as exc:
        return AuditResult(_safe_id(d), ERROR, (), (), f"MalformedCall: {exc}")
    return audit_call(call, corrector)


def _chunk_worker(args):
    chunk, correct = args
    corr = DEFAULT_CORRECTOR if correct else NULL_CORRECTOR
    return [audit_raw(d, corr) for d in chunk]


def default_workers() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # pragma: no cover - non-Linux
        return max(1, os.cpu_count() or 1)


def audit_many(items: Sequence[Any], workers: int = 1, correct: bool = True,
               chunk_size: int = 2000) -> list[AuditResult]:
    """Audit raw call dicts. Output order == input order; len(output) == len(input)."""
    items = list(items)
    if workers <= 1 or len(items) <= chunk_size:
        return _chunk_worker((items, correct))
    chunks = [(items[i:i + chunk_size], correct) for i in range(0, len(items), chunk_size)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(_chunk_worker, chunks))
    return [r for part in parts for r in part]


def digest(results: Iterable[AuditResult]) -> str:
    h = hashlib.sha256()
    for r in results:
        h.update(json.dumps(r.to_dict(), sort_keys=True, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()
