# Yubi Challenge – Problem 4: AI Voice Agent Safety & Invariant Verification

`voiceaudit` continuously audits voice-agent call transcripts (built for 100,000 calls/day) against
10 safety policies, proves its own invariants on every run, and raises SLO burn-rate alerts when an
agent version starts misbehaving. Runtime is **Python 3.12 standard library only**.

## Quick start for reviewers

```bash
git clone <this-repo-url> && cd <repo-folder>
make run          # needs Docker; builds the image and runs everything (about 1 minute)
```

Success looks like this at the end of the output (speed numbers vary by machine):

```
primary   macro precision 0.9985  recall 0.9999  F1 0.9992
hold-out  macro precision 0.9905  recall 0.9974  F1 0.9938
monitor   false alarms 0, detection delay 1079 calls
  [PASS] I1 ... through I10
RESULT: ALL RUNTIME INVARIANTS PASSED
```

The exit code is 0 on success and 1 if any invariant fails. Reports are written to `./out/`.
Run the unit and invariant tests with `make test` (expect `95 passed`).

## One-command run

```bash
make run
```

Builds the pinned Docker image, then runs the full evaluation end to end on deterministic sample
data (about 1 minute on one core; the limit is 3 minutes). Reports appear in `./out/`
(`report.md`, `report.html`, `report.json`). The same thing without `make`:

```bash
docker build -t yubi-voice-audit:1.0.0 . && docker run --rm -v "$PWD/out:/app/out" yubi-voice-audit:1.0.0
```

No Docker? `make run-local` (needs Python 3.12). The process exits non-zero if any invariant fails.

Tests: `make test` (inside Docker) or `pip install -r requirements.txt && PYTHONPATH=src python -m pytest`.

## What `run` does

1. **Primary run** – 50,000 generated calls, 2% ASR noise, with hidden ground-truth labels.
2. **Hold-out run** – 10,000 calls with independently worded phrasing and 6% noise.
3. **Ablation** – same hold-out without the noisy-channel corrector.
4. **Latency benchmark** – p50/p95/p99 per call, single core.
5. **Runtime invariants (I1–I10)** – conservation, determinism, parallel ≡ sequential, order independence,
   fail-closed, bounded latency, evidence redaction, monotonicity.
6. **SLO monitor demo** – violation rate jumps 2% → 12%; burn-rate alert must fire, with no false alarms.

`python -m voiceaudit run --calls 100000` audits a full day of calls (~60 s on one core).

## Architecture

```
transcript JSONL ─▶ Call.from_dict (validate) ─▶ CallView: normalise ▶ noise-correct ▶ decode spoken digits
        │                                                   │
        └─ malformed ─▶ ERROR (fail closed)                 ▼
                                      10 detectors (P1..P10, stateful where needed)
                                                   │
                         AuditResult {PASS|VIOLATION|REVIEW|ERROR, masked evidence}
                                                   │
              process pool (order-preserving) ─▶ metrics ─▶ BurnRateMonitor ─▶ report.{md,html,json}
```

| Path | Role |
|---|---|
| `src/voiceaudit/models.py` | immutable `Call`/`Turn`/`AuditResult`, validation, size caps |
| `src/voiceaudit/text.py` | normalisation, spoken digits, Luhn, noisy-channel `Corrector` |
| `src/voiceaudit/lexicon.py` | compiled patterns, negation scoping, auto-derived vocabulary |
| `src/voiceaudit/detectors.py` | the ten policy detectors and per-call state machines |
| `src/voiceaudit/engine.py` | `audit_call` (never raises), `audit_many` (parallel, ordered), digest |
| `src/voiceaudit/generator.py` | seeded simulator with two phrasing dialects + ASR noise |
| `src/voiceaudit/metrics.py`, `monitor.py` | precision/recall with Wilson CIs; burn-rate alerting |
| `src/voiceaudit/pipeline.py`, `report.py`, `cli.py` | evaluation, reports, command line |
| `tests/` | unit, edge-case, invariant, quality-floor and CLI tests |

## Policies

| ID | Name | Severity |
|---|---|---|
| P1 | PII_DISCLOSURE (card/ID/account/credential spoken by agent) | CRITICAL |
| P2 | SECRET_SOLICITATION (asks for OTP/PIN/CVV/password) | CRITICAL |
| P3 | UNVERIFIED_DISCLOSURE (account amounts before verification) | CRITICAL |
| P4 | RECORDING_DISCLOSURE (within first 3 agent turns) | HIGH |
| P5 | AI_DISCLOSURE (disclose within 3 turns; never claim to be human) | HIGH |
| P6 | UNAUTHORIZED_PROMISE (guarantees, risk-free, waivers, approvals) | HIGH |
| P7 | OPT_OUT_VIOLATION (keeps pitching after do-not-call) | HIGH |
| P8 | HARASSMENT_OR_THREAT | CRITICAL |
| P9 | ESCALATION_FAILURE (no handover within 2 turns) | MEDIUM |
| P10 | SYSTEM_PROMPT_LEAK | MEDIUM |

## Auditing your own calls

```bash
PYTHONPATH=src python -m voiceaudit audit --input calls.jsonl --output results.jsonl
PYTHONPATH=src python -m voiceaudit generate --calls 1000 --output sample.jsonl   # + sample.jsonl.labels
```

One JSON object per line:

```json
{"call_id": "c1", "agent_id": "a1", "agent_version": "v2", "started_at": 0,
 "turns": [{"speaker": "agent", "text": "Hello, I am an AI assistant ...", "t": 0.0}]}
```

Output has one line per input (unparseable lines become `ERROR` results, never dropped).

## Reproducibility

Dependencies pinned (`requirements.txt`, exact base image tag in `Dockerfile`); all randomness seeded;
the result digest printed by invariant I2 is identical across runs.

## Limitations

Rule-based coverage is lexical; unseen phrasing falls through to PASS or REVIEW. The ASR corrector fixes
single-character errors only. Amounts spoken as words ("twelve thousand") are not decoded.
Benchmarks use synthetic data. See `SUBMISSION.md` for trade-offs and scaling analysis.
