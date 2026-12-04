import json
import random

import pytest

from voiceaudit.cli import main
from voiceaudit.monitor import BurnRateMonitor


def stream(mon, n, rate, rng):
    alerts = []
    for _ in range(n):
        a = mon.observe(rng.random() < rate)
        if a:
            alerts.append(a)
    return alerts


def test_no_alert_when_within_slo():
    mon = BurnRateMonitor(slo_max_rate=0.05)
    assert stream(mon, 20_000, 0.02, random.Random(1)) == []
    assert mon.budget_consumed < 1.0


def test_alert_fires_once_and_soon_after_regression():
    mon, rng = BurnRateMonitor(slo_max_rate=0.05), random.Random(2)
    assert stream(mon, 9000, 0.02, rng) == []
    alerts = stream(mon, 6000, 0.12, rng)
    assert len(alerts) == 1                      # edge-triggered, no flapping
    assert 0 <= alerts[0].index - 9000 < 2500    # bounded detection delay


def test_alert_rearms_after_recovery():
    mon, rng = BurnRateMonitor(slo_max_rate=0.05), random.Random(3)
    stream(mon, 5000, 0.02, rng)
    first = stream(mon, 5000, 0.2, rng)
    stream(mon, 8000, 0.01, rng)
    second = stream(mon, 5000, 0.2, rng)
    assert len(first) == 1 and len(second) == 1


@pytest.mark.parametrize("kw", [dict(slo_max_rate=0), dict(slo_max_rate=1), dict(short=0), dict(short=500, long=100)])
def test_invalid_config_rejected(kw):
    with pytest.raises(ValueError):
        BurnRateMonitor(**kw)


def test_cli_generate_then_audit_roundtrip(tmp_path):
    calls, results = tmp_path / "calls.jsonl", tmp_path / "res.jsonl"
    assert main(["generate", "--calls", "300", "--seed", "4", "--output", str(calls)]) == 0
    with open(calls, "a") as f:
        f.write("{not json}\n")
        f.write(json.dumps({"call_id": "bad", "turns": "oops"}) + "\n")
    assert main(["audit", "--input", str(calls), "--output", str(results)]) == 0
    rows = [json.loads(line) for line in open(results)]
    assert len(rows) == 302                       # nothing dropped, even unparseable lines
    assert sum(r["status"] == "ERROR" for r in rows) == 2
    labels = {json.loads(l)["call_id"]: set(json.loads(l)["truth"]) for l in open(str(calls) + ".labels")}
    hits = sum(1 for r in rows[:300] if {v["policy"] for v in r["violations"]} == labels[r["call_id"]])
    assert hits / 300 > 0.95


def test_full_pipeline_exits_zero_on_small_run(tmp_path):
    code = main(["run", "--calls", "3000", "--holdout-calls", "1500", "--out", str(tmp_path / "o")])
    assert code == 0
    report = json.load(open(tmp_path / "o" / "report.json"))
    assert report["passed"] and all(i["passed"] for i in report["invariants"])
    assert (tmp_path / "o" / "report.html").read_text().startswith("<!doctype html>")
