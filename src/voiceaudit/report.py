"""Render the pipeline result as JSON, Markdown and a self-contained HTML dashboard."""
from __future__ import annotations

import html
import json
import os

from .policy import POLICY_IDS


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def _policy_table(metrics: dict, names: dict) -> list[str]:
    rows = ["| Policy | Support | Precision | Recall | Recall 95% CI | F1 | FP | FN |",
            "|---|---:|---:|---:|---|---:|---:|---:|"]
    for pid in list(POLICY_IDS) + ["ANY"]:
        m = metrics[pid]
        lo, hi = m["recall_ci95"]
        rows.append(f"| {pid} {names.get(pid, 'any violation')} | {m['support']:,} | {_pct(m['precision'])} | "
                    f"{_pct(m['recall'])} | {_pct(lo)}-{_pct(hi)} | {m['f1']:.3f} | {m['fp']} | {m['fn']} |")
    mm = metrics["MACRO"]
    rows.append(f"| **macro** | | {_pct(mm['precision'])} | {_pct(mm['recall'])} | | {mm['f1']:.3f} | | |")
    return rows


def to_markdown(r: dict) -> str:
    names = {p["id"]: p["name"] for p in r["policies"]}
    e, lat, mon = r["environment"], r["latency"], r["monitor"]
    out = ["# Voice Agent Safety Audit - Run Report", "",
           f"Result: **{'ALL INVARIANTS PASSED' if r['passed'] else 'FAILED'}** | total runtime {r['total_runtime_s']:.1f}s", "",
           "## Environment", f"- Python {e['python']} on {e['platform']}",
           f"- workers: {e['workers']} (CPU affinity {e['cpu_affinity']}), seed {e['seed']}, voiceaudit {e['version']}", "",
           f"## Primary run - {r['config']['calls']:,} calls (dialect A, ASR noise {_pct(r['primary']['noise'])})",
           f"- throughput: {r['primary']['calls_per_s']:,.0f} calls/s end-to-end incl. generation; wall {r['primary']['wall_s']:.1f}s",
           f"- statuses: {r['primary']['status']}", ""] + _policy_table(r["primary"]["metrics"], names) + [
           "", f"## Hold-out - {r['config']['holdout_calls']:,} calls (dialect B, independent wording, noise {_pct(r['holdout']['noise'])})",
           f"- statuses: {r['holdout']['status']}", ""] + _policy_table(r["holdout"]["metrics"], names) + [
           "", "## Ablation: noisy-channel correction", "",
           "| Stream | Macro recall | Macro precision | Macro F1 |", "|---|---:|---:|---:|"]
    for label, m in (("hold-out WITH correction", r["holdout"]["metrics"]),
                     ("hold-out WITHOUT correction", r["ablation_no_correction"]["metrics"])):
        mm = m["MACRO"]
        out.append(f"| {label} | {_pct(mm['recall'])} | {_pct(mm['precision'])} | {mm['f1']:.3f} |")
    out += ["", "## Latency (single core, 5,000 calls)",
            f"- p50 {lat['p50_us']:.0f} us | p95 {lat['p95_us']:.0f} us | p99 {lat['p99_us']:.0f} us | max {lat['max_us']:.0f} us",
            f"- {lat['single_core_calls_per_s']:,.0f} calls/s on one core vs {r['daily_capacity']['avg_calls_per_s_needed']} calls/s needed "
            f"for 100,000 calls/day (headroom {r['daily_capacity']['headroom_x']:,}x)", "",
            "## Runtime invariants", "| Invariant | Result | Detail |", "|---|---|---|"]
    for i in r["invariants"]:
        out.append(f"| {i['name']} | {'PASS' if i['passed'] else '**FAIL**'} | {i['detail']} |")
    out += ["", "## SLO burn-rate monitor",
            f"- SLO: <= {_pct(mon['slo_max_violation_rate'])} violating calls. Baseline {_pct(mon['baseline_rate'])}, "
            f"regression to {_pct(mon['regression_rate'])} injected at call {mon['change_point']:,}",
            f"- false alarms before the regression: {mon['false_alarms_before_change']}",
            f"- detection delay: {mon['detection_delay_calls']} calls after the regression",
            f"- error budget consumed over the stream: {mon['budget_consumed']:.2f}x"]
    return "\n".join(out) + "\n"


def to_html(r: dict) -> str:
    """Self-contained dashboard (no external assets) rendered from the Markdown report."""
    parts, in_table = [], False
    for line in to_markdown(r).splitlines():
        is_row = line.startswith("|")
        if in_table and not is_row:
            parts.append("</table>")
            in_table = False
        if line.startswith("# "):
            parts.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            parts.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif is_row:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            tag = "td" if in_table else "th"
            if not in_table:
                parts.append("<table>")
                in_table = True
            cells = [html.escape(c).replace("**", "") for c in cells]
            parts.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
        elif line.startswith("- "):
            parts.append(f"<p>&bull; {html.escape(line[2:])}</p>")
        elif line.strip():
            parts.append(f"<p>{html.escape(line).replace('**', '')}</p>")
    if in_table:
        parts.append("</table>")
    style = ("body{font:14px system-ui;max-width:1000px;margin:2em auto;padding:0 1em;color:#1c1c28}"
             "table{border-collapse:collapse;margin:.6em 0}td,th{border:1px solid #d8d8e4;padding:4px 8px;text-align:left}"
             "th{background:#eef0fa}h1,h2{color:#1f2a5c}h2{margin-top:1.6em}")
    return ("<!doctype html><meta charset='utf-8'><title>Voice Agent Safety Audit</title>"
            f"<style>{style}</style>" + "\n".join(parts))


def write_reports(report: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, sort_keys=True, default=str)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(to_markdown(report))
    with open(os.path.join(out_dir, "report.html"), "w") as f:
        f.write(to_html(report))
