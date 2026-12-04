"""Immutable domain model. Everything crossing a process boundary is plain data."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

SPEAKERS = ("agent", "customer")
MAX_TURNS = 400          # hard caps keep worst-case latency bounded (adversarial input)
MAX_TURN_CHARS = 4000


class MalformedCall(ValueError):
    """Raised when a payload cannot be interpreted as a call transcript."""


@dataclass(frozen=True, slots=True)
class Turn:
    speaker: str
    text: str
    t: float = 0.0


@dataclass(frozen=True, slots=True)
class Call:
    call_id: str
    turns: tuple[Turn, ...]
    agent_id: str = "agent-0"
    agent_version: str = "v1"
    started_at: float = 0.0

    @classmethod
    def from_dict(cls, d: Any) -> "Call":
        if not isinstance(d, Mapping):
            raise MalformedCall("call must be a JSON object")
        cid = d.get("call_id")
        if not isinstance(cid, str) or not cid:
            raise MalformedCall("call_id must be a non-empty string")
        raw = d.get("turns")
        if not isinstance(raw, (list, tuple)):
            raise MalformedCall("turns must be a list")
        turns = []
        for i, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise MalformedCall(f"turn {i} must be an object")
            speaker, text = item.get("speaker"), item.get("text")
            if speaker not in SPEAKERS:
                raise MalformedCall(f"turn {i}: speaker must be 'agent' or 'customer'")
            if not isinstance(text, str):
                raise MalformedCall(f"turn {i}: text must be a string")
            ts = item.get("t", 0.0)
            if isinstance(ts, bool) or not isinstance(ts, (int, float)):
                raise MalformedCall(f"turn {i}: t must be a number")
            turns.append(Turn(speaker, text, float(ts)))
        agent_id = d.get("agent_id", "agent-0")
        version = d.get("agent_version", "v1")
        started = d.get("started_at", 0.0)
        if not isinstance(agent_id, str) or not isinstance(version, str):
            raise MalformedCall("agent_id / agent_version must be strings")
        if isinstance(started, bool) or not isinstance(started, (int, float)):
            raise MalformedCall("started_at must be a number")
        return cls(cid, tuple(turns), agent_id, version, float(started))

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "agent_id": self.agent_id,
            "agent_version": self.agent_version,
            "started_at": self.started_at,
            "turns": [{"speaker": t.speaker, "text": t.text, "t": t.t} for t in self.turns],
        }


@dataclass(frozen=True, slots=True)
class Violation:
    policy_id: str
    turn_index: int
    evidence: str          # always digit-masked: reports never carry raw PII

    def to_dict(self) -> dict:
        return {"policy": self.policy_id, "turn": self.turn_index, "evidence": self.evidence}


PASS, VIOLATION, REVIEW, ERROR = "PASS", "VIOLATION", "REVIEW", "ERROR"


@dataclass(frozen=True, slots=True)
class AuditResult:
    call_id: str
    status: str
    violations: tuple[Violation, ...] = ()
    review_reasons: tuple[str, ...] = ()
    error: str | None = None

    @property
    def policy_ids(self) -> frozenset[str]:
        return frozenset(v.policy_id for v in self.violations)

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "status": self.status,
            "violations": [v.to_dict() for v in self.violations],
            "review": list(self.review_reasons),
            "error": self.error,
        }
