# Calibration / reliability audit — Laya 0.7.0 (checkpoint_latest, first 400 valid rows)

## Scope and guardrails
- Interpreter used exclusively: `model/.venv/bin/python` (laya 0.7.0). Nothing was pip-installed.
- Writes only (all new, under `experiments/laya_upgrade/`): `calib_results.json`, `calib_reliability.txt`, `calib_audit.md`.
  No existing file was modified. The run itself was an inline heredoc, not a saved script file, to respect the prefix guardrail.
- Checkpoint: `model/laya_tsp_model/checkpoint_latest`; data: first 400 rows of `data/laya_valid.jsonl`.

## 1. API inspection (Task 1)
Commands (read-only):
- `model/.venv/bin/python -c "from laya.evals import reliability_table, EvalReport, evaluate, Dataset; ..."` — printed signatures and installed source.
- `model/.venv/bin/python -c "import inspect; from laya.evals import evaluate, Example; print(inspect.getsource(evaluate)); print(inspect.getsource(Example))"`
- `model/.venv/bin/python -c "import inspect, laya; from laya import Agent; ..."` plus `from laya.common import ece_score`.

Findings:
- `reliability_table(confidences: Sequence[float], corrects: Sequence[bool], bins: int = 15) -> List[Dict[str, float]]`.
  Rows carry `lo, hi, count, mean_confidence, accuracy, gap`; docstring/source state `sum(count/n * gap)` reproduces ECE at the same bins.
  Bin selection matches `laya.common.ece_score(conf, correct, bins=15)` exactly (same `(conf >= lo if i == 0 else conf > lo) & (conf <= hi)` rule).
- `Dataset(examples: Iterable[Example])`; `Dataset.from_jsonl(path)` exists. `Example` is a dataclass
  `(state, questions, expected, tags=(), language=None, model=None)` with `Example.from_dict(row)` — the rows of
  `laya_valid.jsonl` (`state/questions/expected`) convert directly. `Dataset` validates that `expected` keys ⊆ `questions` keys at construction.
- `EvalReport(config, overall, slices, cases)` with `.reliability(dimension=None, bins=15)`, `.to_json()`, `.to_markdown()`, `.compare()`, `.comparable_to()`.
  `EvalReport.reliability()` reads the same `(confidence, correct)` pairs that `ece` reads.
- `evaluate(runner, dataset, evaluators=None, batch_size=None, on_error="fail", config=None, sort_by_length=False, min_confidence=None) -> EvalReport`.
- **Agent works directly as the runner — no adapter needed.** Per its docstring/source, `evaluate` detects that
  `Agent.predict(state, questions, ...)` takes no `model` kwarg (it is an alias of `system_one`) and drops the kwarg
  when no example names a per-example `model` (it refuses instead if an example does name one). No `model` field exists
  in `laya_valid.jsonl` rows, so this path applies. `_answer_confidence` (the confidence `evaluate` scores) reads
  `answer_confidence` first, then `confidence`, then `max(probabilities)`.
- Caveat on batching: with `batch_size=None` every row is a single `predict` (report config: `chunks=400, rows_alone=400, max_chunk=1`).
  A batched run would also mostly chunk singly here because each row's `criteria` values differ, so chunk signatures never match.

## 2. Primary (robust) method (Task 2)
Single inline run (`model/.venv/bin/python - <<'PY' ... PY`, one process):
1. Load first 400 rows of `data/laya_valid.jsonl`.
2. `agent = Agent("model/laya_tsp_model/checkpoint_latest")` → device `mps`, dtype `torch.float16`.
3. For each row: `res = agent.predict(state, questions)`; take `ans = res["answers"]["next_city"]`.
   - Predicted choice = `ans["choice"]` (verified: equals `argmax(ans["probabilities"])` on all 400 rows; 0 mismatches).
   - **Confidence used = `ans["probabilities"][predicted_choice]`** (probability of the predicted choice).
   - Also recorded per row: `answer_confidence`, `confidence` (entropy field), full probability vector, expected slot,
     correctness, instance size (`TSP Step k/N`), step, depot. All 400 rows succeeded (0 errors).
   - Empirically `answer_confidence == probabilities[predicted_choice]` on every row (mean_abs_diff = 0.0, max_abs_diff = 0.0),
     so the primary and `answer_confidence`-based metrics are identical on this checkpoint — the checkpoint's served
     `answer_confidence` is the raw top probability, not a separately temperature-scaled value.
     First answer observed: `{"type":"choice","choice":"slot_1","probabilities":{"slot_0":0.035,"slot_1":0.3837,...},"confidence":0.1826,"answer_confidence":0.3837,...}`.
4. Metrics via `reliability_table(confs, corrects, bins=15)`; ECE = count-weighted `Σ count/n·gap`;
   verified against `laya.common.ece_score` (bins=15). `brier_top1 = mean((confidence − correct)²)`; NLL loss also computed from expected-slot probabilities.

Primary results (n=400):
| metric | value |
|---|---|
| accuracy | 0.8725 (349/400) |
| mean_confidence | 0.823769 |
| ECE (weighted from 15-bin table) | 0.062948 |
| ECE (`laya.common.ece_score`, 15 bins) | 0.062948 (diff vs weighted = 0.0) |
| brier_top1 | 0.083465 |
| loss (NLL of expected slot, extra) | 0.414305 |

15-bin table: see `calib_reliability.txt`. 10 of 15 bins are populated; observed confidence range 0.2757–0.9289
(no confidences in 0.9333–1.0000); the 0.8667–0.9333 bin holds 277/400 rows (mean_conf 0.9111, accuracy 0.9675, gap 0.0564),
contributing 0.0390 of the 0.0629 ECE. Lower populated bins are mostly over-confident (accuracy < mean_confidence).

## 3. `laya.evals.evaluate()` cross-check (Task 3) — SUCCEEDED
Same process, same agent, same 400 rows:
```python
examples = [Example.from_dict(r) for r in rows]
report = evaluate(agent, Dataset(examples))
report.overall; report.reliability(bins=15)
```
- Status: **success**, no errors, duration 130.76 s. `report.overall` =
  `{"choice_accuracy": 0.8725, "mean_confidence": 0.823769, "ece": 0.062948, "brier": 0.083465, "aurc": 0.023536, "selective_accuracy@50": 1.0, "selective_accuracy@80": 0.95, "latency_p50_ms": 324.4, "latency_p95_ms": 378.4, "cost_per_decision_p50_ms": 324.4, "cost_per_decision_p95_ms": 378.4}`
  (saved in `calib_results.json` under `evaluate_method`, labelled as the `evaluate()` method; its `"brier"` equals the manual `brier_top1` formula here).
- Agreement with primary: choice agreement 400/400 vs manual loop; max |confidence − primary answer_confidence| = 0.0;
  `evaluate`'s 15-bin reliability table is **identical** to the manual `reliability_table` output.
- Note: `evaluate`'s latency figures (p50 324 ms) are higher than the manual loop's average (~231 ms/row) in the same process;
  timings are reported as observed (possible device contention during the run) — the scored answers/metrics are unaffected.

## 4. Comparison vs train_report.json "after" (full 5222) (Task 4)
| metric | train_report "after" (full 5222) | this sample (first 400) | diff (sample − full) |
|---|---|---|---|
| accuracy | 0.855 | 0.8725 | +0.0175 |
| ECE | 0.0535 | 0.0629 | +0.0094 |
| mean_confidence | 0.825 | 0.8238 | −0.0012 |
| brier_top1 | 0.0945 | 0.0835 | −0.0110 |
| loss | 0.4779 | 0.4143 (NLL, extra) | −0.0636 |

**Caveat — subsets differ and the first 400 are not a random sample.** Row-ordering analysis (parsed from `state` strings):
the first 400 rows come from only **9 distinct instances** (sizes 299×60, 220×55, 377×54, 476×53, 477×53, 201×50, 87×43, 27×26,
226×6; 9 distinct depots), whereas the full file has 5222 rows across 90 sizes and 100 depots. Mean step is 142.8 in the first 400
vs 126.5 overall. So the first 400 are trajectory/instance-clustered blocks, heavily weighted to a few large instances.
Expected-slot distribution in the first 400 is roughly uniform (40–60 per slot). With n=400 the accuracy standard error alone is
≈0.017, i.e. the +0.0175 accuracy gap vs the full-set figure is within ~1 SE; the differences above must not be read as
checkpoint drift — they mix subset composition (9 instances only) with sampling noise. Mean confidence, notably, matches the
full set to 0.0012 despite the subset difference.

## 5. Durations, warnings, errors
- Agent load: 1.38 s. Manual predict loop (400 rows): 92.46 s. `evaluate()` (400 rows): 130.76 s. Whole run: 225.01 s.
- Warnings: **none captured.** `warnings.catch_warnings(record=True)` around load and around the predict loop produced
  `load_warnings = []` and `warnings_during_predict = []`; no warning text appeared on stderr either.
- Errors: 0/400 in the manual loop; `evaluate()` completed with `on_error="fail"` (default) and raised nothing.
  Probability vectors sum to 0.9998–1.0002 (served probabilities are rounded). Device contention warning from the tasking
  (another agent may use MPS) did not manifest as an error.

## 6. Verdict on 0.7.0 reliability tooling
**Works.** (a) `reliability_table`'s count-weighted gaps reproduce `laya.common.ece_score` exactly (diff 0.0 at 15 bins);
(b) `evaluate()` accepts a bare `Agent` as runner with no adapter (given `Dataset` of `Example.from_dict` rows and no per-example
`model`), and its `overall` metrics, per-case choices/confidences, and `EvalReport.reliability(bins=15)` table match an
independent manual `Agent.predict` loop exactly on the same 400 rows. Remaining caveats are about interpretation, not tooling:
`evaluate()` scores `answer_confidence` (here identical to top probability, so the two confidence definitions coincide —
on a checkpoint/shape where they differ, `evaluate`'s ECE and a raw-probability ECE would legitimately differ);
batching does not engage when per-row `criteria` differ; and first-400 sampling is instance-clustered, so its ECE (0.0629)
is not directly comparable to the full-5222 figure (0.0535).

## Files
- `experiments/laya_upgrade/calib_results.json` — per-row predictions/confidences/probabilities, primary + secondary metrics,
  15-bin table, ordering analysis, `evaluate()` overall + reliability + config timing, durations, train_report reference.
- `experiments/laya_upgrade/calib_reliability.txt` — the 15-bin reliability table (empty bins shown explicitly).
- `experiments/laya_upgrade/calib_audit.md` — this audit.
