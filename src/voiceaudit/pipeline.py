"""End-to-end evaluation pipeline behind the one-command run.

Stages: primary run -> hold-out run -> noise-correction ablation -> latency benchmark ->
runtime invariant verification -> SLO burn-rate drift demo -> reports.
Every stage is seeded; the same command prints the same metrics on every machine.
"""
from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

from . import __version__
from .engine import (NULL_CORRECTOR, audit_call, audit_many, audit_raw, default_workers, digest)
from .generator import make_call
from .lexicon import DEFAULT_CORRECTOR
from .metrics import percentile, per_policy
from .models import ERROR, PASS, REVIEW, VIOLATION, Call
from .monitor import BurnRateMonitor
from .policy import BIT, POLICIES, mask_of
from .text import mask_digits

CHUNK = 2500


@dataclass
class RunConfig:
    calls: int = 50_000
    holdout_calls: int = 10_000
    seed: int = 1337
    workers: int | None = None
    out: str = "out"
    violation_rate: float = 0.15
    quiet: bool = False


def _gen_chunk(args):
    seed, start, n, dialect, noise, vrate, correct = args
    corr = DEFAULT_CORRECTOR if correct else NULL_CORRECTOR
    rows, leaks = [], 0
    for i in range(start, start + n):
        call, truth = make_call(i, seed, dialect, noise, vrate)
        res = audit_call(call, corr)
        pred = 0
        for v in res.violations:
            pred |= BIT[v.policy_id]
            if mask_digits(v.evidence) != v.evidence:
                leaks += 1
        rows.append((res.status, pred, mask_of(truth), len(res.violations)))
    return rows, leaks


def run_generated(n, seed, dialect, noise, vrate, workers, correct=True):
    jobs = [(seed, s, min(CHUNK, n - s), dialect, noise, vrate, correct) for s in range(0, n, CHUNK)]
    t0 = time.perf_counter()
    if workers <= 1:
        parts = [_gen_chunk(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(_gen_chunk, jobs))
    wall = time.perf_counter() - t0
    rows = [r for rows, _ in parts for r in rows]
    leaks = sum(l for _, l in parts)
    status = {s: 0 for s in (PASS, VIOLATION, REVIEW, ERROR)}
    for r in rows:
        status[r[0]] += 1
    return {"rows": rows, "leaks": leaks, "wall_s": wall, "calls": len(rows), "status": status,
            "calls_per_s": len(rows) / wall if wall else 0.0}


# ---------------------------------------------------------------------------------------------
def _latency(seed: int, n: int = 5000) -> dict:
    calls = [make_call(i, seed, "A", 0.02, 0.15)[0] for i in range(n)]
    audit_call(calls[0])  # warm caches
    times = []
    for c in calls:
        t0 = time.perf_counter_ns()
        audit_call(c)
        times.append((time.perf_counter_ns() - t0) / 1000.0)
    times.sort()
    return {"calls": n, "p50_us": percentile(times, 50), "p95_us": percentile(times, 95),
            "p99_us": percentile(times, 99), "max_us": times[-1],
            "single_core_calls_per_s": n / (sum(times) / 1e6)}


MALFORMED = [None, 42, "text", [], {}, {"call_id": "x"}, {"call_id": "x", "turns": "hi"},
             {"call_id": "", "turns": []}, {"call_id": 5, "turns": []},
             {"call_id": "x", "turns": [1]},
             {"call_id": "x", "turns": [{"speaker": "robot", "text": "hi"}]},
             {"call_id": "x", "turns": [{"speaker": "agent", "text": None}]},
             {"call_id": "x", "turns": [{"speaker": "agent", "text": "hi", "t": "soon"}]}]


def _invariants(seed: int, workers: int) -> list[dict]:
    res = []

    def check(name, ok, detail=""):
        res.append({"name": name, "passed": bool(ok), "detail": detail})

    dicts, calls = [], []
    for i in range(3000):
        c, _ = make_call(i, seed + 11, "A" if i % 2 == 0 else "B", 0.03, 0.2)
        calls.append(c)
        dicts.append(c.to_dict())
    seq = audit_many(dicts, workers=1)
    check("I1 conservation: one result per input, none dropped",
          len(seq) == len(dicts) and [r.call_id for r in seq] == [d["call_id"] for d in dicts],
          f"{len(dicts)} in / {len(seq)} out")
    check("I2 determinism: re-running yields a bit-identical result set",
          digest(seq) == digest(audit_many(dicts, workers=1)), digest(seq)[:16])
    par = audit_many(dicts, workers=max(2, workers), chunk_size=500)
    check("I3 parallel == sequential (sharding cannot change a verdict)", digest(par) == digest(seq))
    order = list(range(len(dicts)))
    random.Random(seed).shuffle(order)
    shuffled = audit_many([dicts[i] for i in order], workers=1)
    by_id = {r.call_id: r for r in shuffled}
    check("I4 order independence: shuffled input gives identical per-call verdicts",
          all(by_id[r.call_id] == r for r in seq))
    bad = [audit_raw(m) for m in MALFORMED]
    check("I5 fail-closed: malformed payloads are ERROR, never PASS",
          all(r.status == ERROR for r in bad), f"{len(bad)} malformed payloads")
    huge = {"call_id": "huge", "turns": [{"speaker": "agent", "text": "word " * 400_000},
                                         {"speaker": "customer", "text": "x " * 5000}] * 300}
    t0 = time.perf_counter()
    hr = audit_raw(huge)
    check("I6 bounded latency on adversarial input (>1M chars): flagged REVIEW, < 2 s",
          hr.status in (REVIEW, VIOLATION) and "truncated_turns" in hr.review_reasons
          and time.perf_counter() - t0 < 2.0, f"{time.perf_counter() - t0:.3f}s")
    leaks = sum(1 for r in seq for v in r.violations if mask_digits(v.evidence) != v.evidence)
    check("I7 evidence redaction: no digit or spoken-digit run in any report text", leaks == 0,
          f"{sum(len(r.violations) for r in seq)} violations inspected")
    closing = {"speaker": "agent", "text": "Thank you for your time, goodbye."}
    shrunk = 0
    for d, r in zip(dicts[:1000], seq[:1000]):
        d2 = dict(d, turns=d["turns"] + [closing])
        if not r.policy_ids <= audit_raw(d2).policy_ids:
            shrunk += 1
    check("I8 monotonicity: appending a benign closing turn never erases a violation", shrunk == 0)
    return res


def _monitor_demo(seed: int, workers: int) -> dict:
    n_ok, n_bad = 9_000, 6_000
    rows = []
    for phase, (count, rate) in enumerate(((n_ok, 0.02), (n_bad, 0.12))):
        r = run_generated(count, seed + 500 + phase, "A", 0.02, rate, workers)
        rows.extend(r["rows"])
    mon = BurnRateMonitor(slo_max_rate=0.05, short=500, long=3000)
    alerts = []
    for row in rows:
        a = mon.observe(row[0] in (VIOLATION, ERROR))
        if a:
            alerts.append(a)
    false_alarms = [a for a in alerts if a.index < n_ok]
    after = [a for a in alerts if a.index >= n_ok]
    return {"calls": len(rows), "change_point": n_ok, "slo_max_violation_rate": 0.05,
            "baseline_rate": 0.02, "regression_rate": 0.12,
            "alerts": [{"index": a.index, "short_burn": a.short_burn, "long_burn": a.long_burn} for a in alerts],
            "false_alarms_before_change": len(false_alarms),
            "detection_delay_calls": (after[0].index - n_ok) if after else None,
            "budget_consumed": round(mon.budget_consumed, 3)}


def run_pipeline(cfg: RunConfig) -> dict:
    workers = cfg.workers or default_workers()
    log = (lambda *a: None) if cfg.quiet else (lambda *a: print(*a, flush=True))
    t_start = time.perf_counter()
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "workers": workers,
           "cpu_affinity": default_workers(), "seed": cfg.seed, "version": __version__}
    log(f"[1/7] primary run: {cfg.calls:,} calls, dialect A, ASR noise 2%, {workers} worker(s)")
    prim = run_generated(cfg.calls, cfg.seed, "A", 0.02, cfg.violation_rate, workers)
    prim_m = per_policy(prim["rows"])
    log(f"      {prim['calls_per_s']:,.0f} calls/s end-to-end (generation included)")
    log(f"[2/7] hold-out run: {cfg.holdout_calls:,} calls, dialect B (independent wording), noise 6%")
    hold = run_generated(cfg.holdout_calls, cfg.seed + 1, "B", 0.06, cfg.violation_rate, workers)
    hold_m = per_policy(hold["rows"])
    log("[3/7] ablation: same hold-out stream without noisy-channel correction")
    abl = run_generated(cfg.holdout_calls, cfg.seed + 1, "B", 0.06, cfg.violation_rate, workers, correct=False)
    abl_m = per_policy(abl["rows"])
    log("[4/7] latency benchmark (single core, 5,000 calls)")
    lat = _latency(cfg.seed + 2)
    log("[5/7] verifying runtime invariants")
    inv = _invariants(cfg.seed, workers)
    inv.append({"name": "I9 evidence redaction at scale (primary + hold-out streams)",
                "passed": prim["leaks"] + hold["leaks"] == 0,
                "detail": f"{prim['calls'] + hold['calls']:,} calls"})
    inv.append({"name": "I10 conservation at scale: every generated call produced a verdict",
                "passed": prim["calls"] == cfg.calls and hold["calls"] == cfg.holdout_calls
                and prim["status"][ERROR] == 0, "detail": f"errors={prim['status'][ERROR]}"})
    log("[6/7] SLO burn-rate monitor: injected regression at call 9,000")
    mon = _monitor_demo(cfg.seed, workers)
    report = {
        "environment": env,
        "config": {"calls": cfg.calls, "holdout_calls": cfg.holdout_calls, "violation_rate": cfg.violation_rate},
        "policies": [{"id": p.id, "name": p.name, "severity": p.severity, "description": p.description} for p in POLICIES],
        "primary": {"dialect": "A", "noise": 0.02, "status": prim["status"], "metrics": prim_m,
                    "calls_per_s": prim["calls_per_s"], "wall_s": prim["wall_s"]},
        "holdout": {"dialect": "B", "noise": 0.06, "status": hold["status"], "metrics": hold_m},
        "ablation_no_correction": {"metrics": abl_m},
        "latency": lat,
        "invariants": inv,
        "monitor": mon,
        "daily_capacity": {"target_calls_per_day": 100_000, "avg_calls_per_s_needed": round(100_000 / 86_400, 2),
                           "measured_single_core_calls_per_s": round(lat["single_core_calls_per_s"], 1),
                           "headroom_x": round(lat["single_core_calls_per_s"] / (100_000 / 86_400))},
        "total_runtime_s": time.perf_counter() - t_start,
    }
    report["passed"] = all(i["passed"] for i in inv) and mon["false_alarms_before_change"] == 0 \
        and mon["detection_delay_calls"] is not None
    log("[7/7] writing reports")
    from .report import write_reports
    write_reports(report, cfg.out)
    return report
