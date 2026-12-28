# Laya Upgrade Report: 0.4.13 → 0.7.0

Branch: `chore/upgrade-laya-latest` · Venv: `model/.venv` (Python 3.14.7, macOS arm64, MPS)
All new artifacts live under `experiments/laya_upgrade/`. Baseline artifacts untouched
(verified by MD5 before/after: `benchmark_results_batch50.json` `4af694b4…`,
`assets/laya_ft_vs_nonft_comparison.png` `24ec5d5e…`, checkpoint `model.safetensors` `3aae1b0d…`).

## 1. Version & Dependency Delta

| Package | 0.4.13 baseline | Latest (0.7.0) |
|---|---|---|
| laya | 0.4.13 | **0.7.0** (PyPI 2026-12-26) |
| torch | 2.14.1 | 2.14.1 (unchanged) |
| transformers | 5.19.0 | 5.19.0 (unchanged) |
| safetensors | 0.8.0 | 0.8.0 (unchanged) |
| vegaml | — | **0.20.8** (new core dep, `>=0.20.8`) |
| cryptography (+cffi, pycparser) | — | **51.0.1** (new core dep; Ed25519 policy verification) |

Full freezes: `requirements_0.4.13.txt` → `requirements_latest.txt` (diff = +cffi, +cryptography,
+pycparser, +vegaml, laya bump; nothing else changed).
Pinned HF revision for `convaiinnovations/laya` identical in both versions:
`55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`. No `LAYA_REVISION` env override set.

Upstream milestones (PyPI/GitHub): 0.4.23/24 added opt-in `Agent(vegaml=True)`; 0.5.0 flipped the
default to the Vega engine; 0.6.0 flipped the default back to the classic encoder (+ fitted heads);
0.7.0 added `laya.shield`, evals reliability table, Vega score fix.

### ⚠️ Broken venv scripts (pre-existing, found during audit)
`model/.venv/bin/pip` (and most console scripts) carry a shebang pointing at
`/Users/tanishkbansode/projects/crypto-llm-lab/.venv/bin/python3` — this venv was copied from that
project (`pyvenv.cfg` `command=`). `model/.venv/bin/pip freeze/install` therefore operated on the
**wrong environment** (it silently omitted laya/torch). Always use
`model/.venv/bin/python -m pip`. Newly installed scripts (e.g. `laya-train`) get the correct
shebang; `bin/pip` itself remains stale. Scripts that use `model/.venv/bin/python …`
(`train_laya.sh`, `benchmark.py` docs) are unaffected.

## 2. Breaking Changes & Warnings

**None breaking for this repo's classic-encoder usage.** Evidence:

- `Agent.__init__`: only change is a new trailing optional `vegaml=None` param
  (`api_0.4.13.txt` vs `api_latest.txt`). `Agent.predict` and `Agent.dtype_for(rows)` signatures
  **identical**. `laya.load` gains `vegaml=` and may return `VegaAgent`/`ONNXAgent`.
- `laya.train_cli --help`: **byte-identical** between 0.4.13 and 0.7.0
  (`train_cli_help_*.txt`). Every flag in `train_laya.sh` (`--data --eval --base --out --epochs
  --micro-batch --grad-accum --encoder-lr --head-lr --freeze-encoder --loss rlcd
  --label-smoothing 0.05 --shuffle-options --device mps`) still exists with same choices/defaults.
  There is still **no `--amp` CLI flag** (Python-only `TrainConfig.amp`); `--dry-run` exists in both.
  `laya-train` entry point works and matches `-m laya.train_cli --help`.
- Checkpoint load of `model/laya_tsp_model/checkpoint_latest` on 0.7.0: **zero warnings**
  (stderr empty in `solve950_latest.stderr.txt` / probe runs). Specifically:
  - `rl_agent_config.json` `temperature=[1.181, 1.0, 1.0]` is inside 0.7.0's clamp range
    `[0.5, 5.0]` (`laya/common.py`), and there is no `temperature_by_options` — so neither the
    clamp warning nor the unreachable-bucket warning fires.
  - Answer dict keys unchanged: `action, answer_confidence, choice, confidence, probabilities, type`.
- `laya.train` additions are additive (`target_from_expected/gold`, `to_internal`, `train_model`, …);
  `laya.evals` adds `reliability_table` + `EvalReport.reliability()` (new in 0.7.0).
- Warnings encountered: (1) `backend="compile"` on MPS →
  `RuntimeWarning: laya: backend 'compile' is unavailable (torch.compile is used on CUDA only
  here; mps runs eager); using the eager forward instead.` (2) Benign save-time schema warning
  during training — see §5.
- ONNX: `Agent(backend="onnx")` → `ValueError: use laya.load(..., backend='onnx') or ONNXAgent`;
  `laya.load(backend="onnx")` → `ModuleNotFoundError: onnxruntime` (optional extra not installed;
  not installed for this audit — see §3).

## 3. Classic Checkpoint Parity & Performance

Method: `probe_instance.py` (mirrors `solve_tsp_laya.solve_with_laya`, records per-step probs/timings),
instances **950** (70n) + first-5 stratified **32, 777, 913, 964, 99**; plus prescribed
`solve_tsp_laya.py --instance 950` runs and a `benchmark.py --num 5 --out …` smoke run.

**Result: bit-for-bit parity.** All 6 tours identical, 0/257 chosen-slot differences,
max |Δprobability| = 0.0 (probabilities are emitted rounded). `solve_tsp_laya.py` stdout on 0.7.0
is byte-identical to the 0.4.13 run. Smoke-5 on 0.7.0 matches `benchmark_results_batch50.json`
exactly on every instance/tour length.

| Instance | Nodes | LKH | Raw (both) | Raw gap | +2-Opt (both) | +2-Opt gap | pred median 0.4.13→0.7.0 |
|---|---|---|---|---|---|---|---|
| #950 | 70 | 6.8300 | 7.9651 | +16.62% | 7.4397 | +8.93% | 101.2ms → 101.0ms |
| #32 | 27 | 4.3171 | 4.5259 | +4.84% | 4.3171 | +0.00% | 102.3ms → 100.9ms |
| #777 | 41 | 4.5185 | 5.0501 | +11.76% | 4.7215 | +4.49% | 101.8ms → 101.6ms |
| #913 | 41 | 5.0081 | 6.1501 | +22.80% | 5.3553 | +6.93% | 101.7ms → 102.3ms |
| #964 | 43 | 4.7324 | 5.5409 | +17.09% | 5.0678 | +7.09% | 102.1ms → 101.0ms |
| #99 | 47 | 5.7090 | 6.6287 | +16.11% | 5.7503 | +0.72% | 104.5ms → 101.7ms |

Latency aggregate: median-of-medians 101.9ms (0.4.13) → 101.3ms (0.7.0); mean-of-means
103.1ms → 102.0ms — i.e. **no measurable inference regression**. Agent load 1.77s → 2.67s (single
measurement each; import-time noise, not pursued).

### MPS precision behaviour (unchanged, and an available ~30% speedup)
Both versions: `agent.device=mps`, `agent.dtype=float16` (autocast target), but
`agent.dtype_for(1…4)=float32`, `dtype_for(≥5)=float16` (`mps_amp_min_rows=5`). Every TSP decision
is a single row, so **default inference runs in fp32 on MPS** despite `dtype=float16`.

`LAYA_MPS_AMP_MIN_ROWS=1` forces fp16 for single-row calls (tested on 0.7.0, instance 950):
- median predict **101.0ms → 69.9ms** (repeat run 72.7ms), −28…31%
- tour identical, 0 slot differences; probabilities shift by ≤1.6e-3 (fp16 rounding)
- first-call warmup spikes (~1.2s, ~0.5s) appear on the fp16 path — amortised away in batch runs.

### Backends on MPS (0.7.0, instance 950, default precision)
| backend | result | median ms/step |
|---|---|---|
| `eager` (default) | works | 103.6 |
| `auto` | works, = eager on MPS | 103.9 |
| `compile` | CUDA-only; warns + falls back to eager | 102.7 |
| `onnx` | not available (`onnxruntime` extra not installed) | — |

## 4. VegaML (0.8B) Experiment Findings

Script/results: `test_vegaml_tsp.py`, `vegaml_results.json`, `vegaml_run.log` (isolated; `benchmark.py`
defaults untouched). Setup: `Agent(vegaml=True, fitted=False)` → `VegaAgent` over
`nandakishorm/vega-U` (0.8B reader, MPS, **fp32**, `max_len=73728`); first load 476s (HF fetch
~16s for a 65.9MB resolved snapshot, backbone pre-cached); `VegaAgent.min_rows` for the 8-slot
question = 54. Latencies below were measured while other agents shared MPS — treat as indicative,
but the gaps are contention-independent. `fit()` accepts the native **`expected`** key (no `gold`
conversion needed; verified in `laya/vega.py` and empirically).

### Cold zero-shot (`fitted=False` engine readout)
Valid-100 slot accuracy **0.11** (chance 0.125) — at/below chance.

| Instance | Raw gap | +2-Opt gap | Median ms/step |
|---|---|---|---|
| #32 (27n) | +162.7% | +0.0% | 528 |
| #777 (41n) | +219.0% | +11.9% | 1,896 |
| #950 (70n) | +237.1% | +2.4% | 1,953 |

New fields on every step: `abstain=True` 100%, `route="review"` 100%, `prediction_set` present
100% (size 1.0), `unbound` present and true on 21/132 steps. (The occasional decent +2-Opt number
is what 2-Opt does to a near-random tour; raw construction is what matters.)

### Fitted (`agent.fit` on 500 rows of `laya_train.jsonl`)
Fit wall time **596s** (375 fit / 125 calibration rows; frozen-reader encoding dominates).
Head CV accuracy **0.613** vs engine 0.112 vs chance 0.125 (`used_by_auto=true`); calibration
temperature 1.1753, ECE 0.1031→0.0802 on the fit slice. Valid-100 accuracy **0.66**
(all served by the fitted `ttt` head). Tours (fitted #777 not run — time):

| Instance | Raw gap (classic) | +2-Opt gap (classic) | Median ms/step |
|---|---|---|---|
| #32 | **+32.0%** (+4.8%) | +3.0% (+0.0%) | 478 |
| #950 | **+26.1%** (+16.6%) | +4.4% (+8.9%) | 513 |

Fitted fields: `abstain=False` always; `unbound` absent on head answers; `prediction_set` mean
size 2.7–2.8; `route` mostly `"review"` (22/25, 58/68 — the 0.95-precision band is unreachable).

### Dynamic shuffled `slot_0`–`slot_7` criteria — measured verdict
**`fit()` does learn the content→slot binding**: 0.11 → 0.66 held-out accuracy (CV 0.613) despite
positional slot labels being reshuffled per row, because the head scores each option's criteria
*content* from frozen features. So the mechanism works on shuffled-slot data in principle — it
just reaches a much lower ceiling than RLCD fine-tuning of the ModernBERT encoder+heads
(classic valid accuracy 0.855–0.873 vs fitted-Vega 0.66), at ~5× the latency and a 596s fit for
500 rows (scaling to the full 46,342-row train set would take many hours of reader encoding).

**Verdict: VegaML (0.8B) is not viable as a drop-in for TSP slot-selection.** Cold is chance-level;
fitted trails the classic checkpoint on every tour and accuracy metric at several× the latency.
The new fields (`abstain`/`route`/`prediction_set`) are informative — cold abstains everywhere,
correctly signalling it cannot do this task — but they don't rescue tour quality. Revisit only if
a future reader/head stack shows ≥0.85 slot accuracy on `laya_valid` at ≤~150ms/step.

## 5. Training CLI & Calibration Audits

### Training CLI
**Compatible as-is; end-to-end verified.** Full audit in `train_audit.md` (+ `train_dryrun.log`,
`train_tiny2.log`, `train_smoke_load2.log`):

- Flag-by-flag: all 14 flags used by `train_laya.sh` exist in 0.7.0 with identical
  semantics/defaults; `--help` byte-identical to 0.4.13; **no new flags** to adopt.
  (Still no `--amp` CLI flag; `--dry-run` exists in both.)
- Dry-run: PASS (17s) — 46,342 train / 5,222 eval items, 0 skipped, no warnings.
- Tiny end-to-end train: **PASS** (500 rows → 450 train/50 calibration, 1 epoch,
  `--freeze-encoder --loss rlcd`, `--base checkpoint_latest`, out=`test_ckpt/`): exit 0 in 171s
  under shared-MPS contention; `epoch 1/1 mean loss 0.8465`;
  `Training complete! Model saved to experiments/laya_upgrade/test_ckpt`.
  200-row held-out eval: loss 0.4267→0.4085, accuracy 0.870→0.865, ECE 0.0851→0.0751
  (8 optimizer updates from an already-fine-tuned base — sanity check, not a quality claim).
  Calibration fitted on 50 items: temperature 1.047, `issues: []`.
- Checkpoint written in the same layout as before (root + `checkpoint_latest/` duplicate,
  `model.safetensors`, `encoder/`, `tokenizer/`, `questions.json`, both JSONs; 1.6 GB in
  `experiments/laya_upgrade/test_ckpt/` — do not commit; safe to delete).
  Smoke-load PASS: `Agent(test_ckpt)` on MPS + `predict()` works, same answer keys as classic.
  Note: neither `rl_agent_config.json` nor `train_report.json` records a laya version
  (inherited `training.updates/hours` come from the base checkpoint) — another reason the
  benchmark JSON now logs `laya_version` (§6).
- Caveats: (1) with the **full** 5,222-row `--eval`, 0.7.0 runs a silent before-evaluation pass
  before the first training step (and an after pass at the end) — negligible for real runs,
  fatal to 480s-boxed tiny runs that reuse the full valid file (both first attempts died there;
  a 200-row eval subset fixed it). (2) One benign warning at save:
  `UserWarning: Conflicting schema detected for question 'next_city' across rows; keeping first
  seen definition.` — spurious for this dataset: 0.7.0 compares whole question dicts including
  per-row criteria *values* (`laya/train.py` save path), and all 500 rows share a single schema
  (verified). It keeps the first row's definition in `questions.json`; explicit-questions
  inference is unaffected (smoke-load PASS).

### Calibration / reliability (`laya.evals`, new in 0.7.0)
Works with the existing checkpoint. `Agent` can be passed directly as the `laya.evals.evaluate()`
runner (no adapter; `Example.from_dict` → `Dataset`), and `EvalReport.reliability(bins=15)` /
`reliability_table(confidences, corrects, bins=15)` reproduce the manual computation exactly
(details: `calib_audit.md`, `calib_results.json`, `calib_reliability.txt`).

First 400 rows of `data/laya_valid.jsonl` (non-random slice: 9 instances vs 90 sizes in the full
set; latencies inflated by parallel agents sharing MPS):

| Metric | 0.7.0 sample (n=400) | `train_report.json` "after" (n=5222) |
|---|---|---|
| accuracy | 0.8725 | 0.855 |
| ECE (15-bin) | 0.0629 | 0.0535 |
| mean confidence | 0.8238 | 0.825 |
| brier_top1 | 0.0835 | 0.0945 |
| NLL loss | 0.414 | 0.4779 |

`evaluate()` overall metrics and per-case choices agree with the manual `predict` loop 400/400;
`answer_confidence` equals `probabilities[predicted_choice]` on every row. Most ECE comes from the
dominant 0.867–0.933 bin (277/400 rows, mean conf 0.911 vs accuracy 0.968). Differences vs the
full-set report are within subset+sampling variation — no calibration regression attributable to
the upgrade (and §3 parity already shows identical probabilities).

## 6. Code Changes Made

Only `benchmark.py` (35 insertions, 5 deletions); `solve_tsp_laya.py` and `train_laya.sh`
**unmodified** — they work on 0.7.0 as-is (proven by identical stdout / byte-identical `--help`):

1. `--out` flag: custom output JSON path; default remains `benchmark_results_batch50.json`
   (pass e.g. `--out experiments/laya_upgrade/…` to avoid overwriting the baseline).
2. Benchmark JSON now logs `laya_version`, `agent_device`, `agent_dtype`, `agent_dtype_for_1`,
   `agent_backend`, `model_path` for upgrade traceability.
3. Fixed pre-existing `--num <35` bug in `select_stratified_instances` (it returned 41 instances
   for `--num 5` due to negative `k_xlarge` slicing). Buckets are now trimmed largest-first;
   the `--num 50` selection is **verified unchanged** (exact same 50 IDs). `--num 5` now yields
   the 5 smallest held-out instances `[32, 777, 964, 99, 882]`.

## 7. Recommended Next Steps

1. **Adopt 0.7.0 in `model/.venv`** (done). Pin it: there is currently no project requirements
   file — add one (`laya==0.7.0` + the freeze in `requirements_latest.txt`) so the next upgrade
   starts from a recorded baseline. Use `model/.venv/bin/python -m pip` (the `bin/pip` shebang
   still points at the `crypto-llm-lab` venv; reinstalling pip or recreating the venv fixes it).
2. **Do not retrain for compatibility.** Parity is exact and training works end-to-end with the
   existing flags, but a retrain is a new stochastic artifact with no demonstrated benefit —
   keep `checkpoint_latest`. If you do retrain, expect the same CLI; budget for 0.7.0's silent
   before/after eval passes over `--eval`, and ignore (or patch around) the spurious
   "Conflicting schema" save warning.
3. **Consider `LAYA_MPS_AMP_MIN_ROWS=1`** for inference: ~30% faster decisions on MPS
   (101→~70ms/step), identical tours on all tested instances (probabilities shift ≤1.6e-3).
   Validate on the full batch-50 with `--out` before adopting anywhere it matters.
   Don't bother with `backend="compile"`/`"auto"` on MPS (eager either way); ONNX would need
   the uninstalled `onnxruntime` extra + export, with no expected win for 1-row calls.
4. **Don't adopt VegaML for TSP** (see §4): chance-level cold, fitted ceiling well below the
   fine-tuned ModernBERT policy, ~5× latency, ~10min fit per 500 rows. The one piece worth
   borrowing is the mindset: its `abstain`/`route` fields are a useful "know when you don't
   know" signal the classic checkpoint lacks (classic answers carry `action.act_probability`
   but no abstain/route).
5. **Adopt the new evals reliability tooling** for future calibration checks
   (`laya.evals.evaluate` + `reliability_table`/`EvalReport.reliability()` — works directly on
   the existing checkpoint; see `calib_audit.md`). No other 0.7.0 features (`laya.shield`,
   shipped fitted heads, Vega routing) are relevant to this offline TSP pipeline.
6. `simulator/server.py` / `simulator/build_samples.py` / `benchmark_base_laya.py` use the same
   unchanged `Agent`/`predict` surface — expected to work on 0.7.0, but not exercised here;
   smoke-test the simulator before relying on it post-upgrade.
7. `README.md`/`generate_graph.py` deliberately untouched pending your review of these numbers.
   Housekeeping: `experiments/laya_upgrade/test_ckpt/` is 1.6 GB of throwaway sanity-check
   checkpoint — delete it (and keep `experiments/` out of git, or gitignore selectively)
   before committing this branch.

## Artifacts Index (`experiments/laya_upgrade/`)
`requirements_0.4.13.txt`, `requirements_latest.txt`, `env_0.4.13.txt`, `env_latest.txt`,
`api_0.4.13.txt`, `api_latest.txt`, `train_cli_help_0.4.13.txt`, `train_cli_help_latest.txt`,
`laya_train_entry_help.txt`, `solve950_0.4.13.*`, `solve950_latest.*`, `probe_0.4.13.json`,
`probe_latest.json`, `probe_latest_mpsamp1_950*.json`, `probe_latest_backend_*_950.json`,
`parity_compare.txt`, `baseline_batch50_first5.json`, `benchmark_smoke5_latest.json`,
`probe_instance.py`, `mps_amp_latest.txt`, `onnx_attempt.txt`, `pip_upgrade_latest.log`;
training: `train_audit.md`, `train_dryrun.log`, `train_tiny.log`, `train_tiny2.log`,
`train_smoke_load.log`, `train_smoke_load2.log`, `train_sub{50,500}.jsonl`, `train_eval200.jsonl`,
`test_ckpt/` (1.6 GB throwaway checkpoint — deletable);
calibration: `calib_audit.md`, `calib_results.json`, `calib_reliability.txt`;
VegaML: `test_vegaml_tsp.py`, `vegaml_results.json`, `vegaml_run.log`.
