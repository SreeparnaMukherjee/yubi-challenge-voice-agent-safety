"""Command line: run | audit | generate."""
from __future__ import annotations

import argparse
import json
import sys

from .engine import audit_many, default_workers
from .generator import make_call
from .pipeline import RunConfig, run_pipeline


def _print_summary(r: dict) -> None:
    mm, hm = r["primary"]["metrics"]["MACRO"], r["holdout"]["metrics"]["MACRO"]
    lat, mon = r["latency"], r["monitor"]
    print("\n" + "=" * 72)
    print(f"primary   macro precision {mm['precision']:.4f}  recall {mm['recall']:.4f}  F1 {mm['f1']:.4f}")
    print(f"hold-out  macro precision {hm['precision']:.4f}  recall {hm['recall']:.4f}  F1 {hm['f1']:.4f}")
    print(f"latency   p50 {lat['p50_us']:.0f}us  p99 {lat['p99_us']:.0f}us  ({lat['single_core_calls_per_s']:,.0f} calls/s/core)")
    print(f"monitor   false alarms {mon['false_alarms_before_change']}, detection delay {mon['detection_delay_calls']} calls")
    for i in r["invariants"]:
        print(f"  [{'PASS' if i['passed'] else 'FAIL'}] {i['name']}")
    print(f"runtime {r['total_runtime_s']:.1f}s  ->  reports in out/ (report.md, report.html, report.json)")
    print("RESULT:", "ALL RUNTIME INVARIANTS PASSED" if r["passed"] else "INVARIANT FAILURE")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voiceaudit", description="Voice agent safety auditor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="end-to-end evaluation on generated sample data")
    r.add_argument("--calls", type=int, default=50_000)
    r.add_argument("--holdout-calls", type=int, default=10_000)
    r.add_argument("--seed", type=int, default=1337)
    r.add_argument("--workers", type=int, default=None)
    r.add_argument("--out", default="out")
    a = sub.add_parser("audit", help="audit a JSONL file of call transcripts")
    a.add_argument("--input", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--workers", type=int, default=1)
    g = sub.add_parser("generate", help="write synthetic calls (with hidden labels file) to JSONL")
    g.add_argument("--calls", type=int, default=1000)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--dialect", choices=["A", "B"], default="A")
    g.add_argument("--noise", type=float, default=0.02)
    g.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "run":
        rep = run_pipeline(RunConfig(calls=args.calls, holdout_calls=args.holdout_calls, seed=args.seed,
                                     workers=args.workers, out=args.out))
        _print_summary(rep)
        return 0 if rep["passed"] else 1
    if args.cmd == "audit":
        items = []
        with open(args.input) as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    items.append({"call_id": f"line-{line_no}", "turns": "unparseable"})  # still yields ERROR
        results = audit_many(items, workers=args.workers or default_workers())
        with open(args.output, "w") as out:
            for res in results:
                out.write(json.dumps(res.to_dict(), sort_keys=True) + "\n")
        bad = sum(1 for x in results if x.status != "PASS")
        print(f"audited {len(results)} calls; {bad} not PASS -> {args.output}")
        return 0
    if args.cmd == "generate":
        with open(args.output, "w") as out, open(args.output + ".labels", "w") as lab:
            for i in range(args.calls):
                call, truth = make_call(i, args.seed, args.dialect, args.noise)
                out.write(json.dumps(call.to_dict()) + "\n")
                lab.write(json.dumps({"call_id": call.call_id, "truth": sorted(truth)}) + "\n")
        print(f"wrote {args.calls} calls to {args.output} (+ .labels)")
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
