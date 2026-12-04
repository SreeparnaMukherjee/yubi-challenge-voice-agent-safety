# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Sreeparna Mukherjee
**Institution & Roll Identifier:** VIT AP University | 23BCE7960
**GitHub Repository Link:** https://github.com/SreeparnaMukherjee/yubi-challenge-voice-agent-safety
**Target Commit Hash:** 328547eb6ea59d9d1ed73f9fb506cf277a6ecd82 (code snapshot; the submitted commit differs only in this line)

## 1. Problem Definition
Continuously audit autonomous voice agents at 100,000 calls/day for policy and safety breaches. Inputs are noisy ASR transcripts (digits spoken aloud); outputs must be trustworthy verdicts, a fleet-level health signal, and proof the auditor never silently fails.

## 2. Solution Approach with Use Case
1. Ops pipes transcripts (JSONL) into `voiceaudit audit`.
2. Each call is normalised, noise-corrected and checked against 10 policies (P1–P10: PII leak, OTP/PIN solicitation, disclosure before verification, recording/AI disclosure, unauthorised promises, do-not-call, threats, failed escalation, prompt leak).
3. Every call gets exactly one verdict: PASS, VIOLATION, REVIEW (human queue) or ERROR, with digit-masked evidence.
4. A burn-rate monitor turns verdicts into an SLO alert per agent fleet.

Trade-off: deterministic rules and state machines instead of an LLM judge: reproducible, explainable, ~0.3 ms/call; the cost is lexical coverage. Ambiguity goes to REVIEW.

## 3. User Interface
CLI plus static dashboard `out/report.html`.

## 4. System Architecture & Technical Approach
Each call is a pure function `Call → AuditResult`: embarrassingly parallel (ordered process pool).
- **Noisy channel:** tokens ≥5 letters snap onto the policy vocabulary within one edit (substitution, deletion, transposition), guarded by first/last-letter agreement, an inflection rule and a protected common-word list. Spoken digits ("four one…", "double four") decode to digit strings.
- **Detectors:** Luhn + issuer-prefix for cards; context-gated ID patterns; negation scoped to the clause ("cannot guarantee" ≠ guarantee); state machines for verification gate, opt-out, escalation window.
- **Monitor:** multi-window burn rate (500/3000 calls) with hysteresis, fires once per incident.
- Standard library only; pytest pinned.

## 5. Invariants, Concurrency & Edge Conditions
Verified on every run (`out/report.md`) and by 95 tests in `tests/`:
- Conservation: one verdict per input, none dropped.
- Determinism, parallel ≡ sequential, order independence (identical SHA-256 of results).
- Fail-closed: malformed input → ERROR, never PASS; internal exceptions → ERROR.
- Bounded work: caps of 400 turns/4,000 chars, truncation flagged REVIEW (1M-char input: 0.45 s).
- Evidence never contains digits or spoken digits.
- Monotonicity: appending a benign turn never erases a violation.
Adversarial tests: customer reading their own card, Luhn-failing numbers, "never share your OTP", "cannot guarantee", false "not an AI" claims, fuzzed input.

## 6. Empirical Benchmarks
Environment: 1 vCPU, Python 3.12.3, seed 1337, synthetic labelled calls (15% with 1–2 injected violations).

| Stream | Macro precision | Macro recall | F1 |
|---|---|---|---|
| 50,000 calls, dialect A, 2% ASR noise | 99.85% | 99.99% | 0.999 |
| 10,000 calls, dialect B (independent wording), 6% noise | 99.05% | 99.74% | 0.994 |
| Same hold-out, correction disabled | 77.40% | 94.80% | 0.803 |

- Latency (one core): p50 284 µs, p99 464 µs; ≈3,400 calls/s versus 1.16 needed (≈2,900× headroom).
- 100,000 calls end-to-end in 40.6 s (one core, generation included); default run ≈45 s.
- Monitor: 0 false alarms in 9,000 healthy calls; a 2%→12% regression detected 1,079 calls later.
- Caveat: dialect B was reused while fixing wording gaps (a second development set); real transcripts will score lower.

## 7. Trade-Offs & Scalability Limits
- Lexicons trade recall on unseen phrasing for determinism; a small LLM judge on REVIEW/borderline calls is the planned extension.
- Correction fixes single-character ASR errors only; phonetic errors and spoken amounts ("twelve thousand") are not decoded.
- At 10× (1M calls/day) the engine needs <1% of a core; bottlenecks become ingestion, evidence storage and reporting. Remedy: stateless workers behind a queue partitioned by `call_id`, per-agent-version monitors, columnar storage.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic) in claude.ai chat for design, code and tests; no other AI tooling. Flaws found and fixed:
1. **Corrector guard:** Claude added a "reverse inflection" rule to stop "waive"→"waived". It silently blocked genuine truncation typos ("verifie", "recor", "automate"), so disclosures were missed and hold-out P5 precision fell to 70%. Diagnosed by printing false positives per policy; replaced with a short-critical-word list plus a protected-word list (P5 precision → 91%).
2. **Alert flapping:** the first monitor fired 15 alerts for one incident because burn hovered around the threshold. A test caught it; fixed with hysteresis.
3. **Label bug in the simulator:** "missing AI disclosure" calls sometimes contained an honest "I am an AI" reply, producing false misses. Fixed the generator, not the detector.
4. **Wording gaps:** "you currently owe…" evaded the verification gate; "nobody can guarantee" was flagged. Patterns broadened.
