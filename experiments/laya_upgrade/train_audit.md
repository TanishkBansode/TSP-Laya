# Laya 0.7.0 training CLI audit — `train_laya.sh` compatibility

Date: 2026-12-27 (~19:44–20:02 IST) · Interpreter: `model/.venv/bin/python` (Python 3.14.7) ·
Package: `laya==0.7.0` (`laya.__version__` and `importlib.metadata.version('laya')` both `0.7.0`) ·
No pip used, nothing installed, no repo files modified (only new files under
`experiments/laya_upgrade/` with `train_` prefix, plus the specified `test_ckpt` output path —
which was never created, see §3). `model/laya_tsp_model/` was only read (as `--base`);
`benchmark_results_batch50.json` untouched.

Evidence files: `train_cli_help_latest.txt` vs `train_cli_help_0.4.13.txt` (pre-existing),
`train_dryrun.log`, `train_tiny.log`, `train_sub50.jsonl`, `train_sub500.jsonl`,
`train_smoke_load.log`.

> Note: another agent was using MPS concurrently (`test_vegaml_tsp.py`, PID 96717, started
> 19:46, still running at 20:02). All timings below are indicative only.

## 1. Flag-by-flag audit (`train_laya.sh` vs `laya.train_cli --help`)

Verification commands:

```
model/.venv/bin/python -m laya.train_cli --help      # exit 0; live output identical to saved train_cli_help_latest.txt
diff experiments/laya_upgrade/train_cli_help_0.4.13.txt experiments/laya_upgrade/train_cli_help_latest.txt
# -> no differences (empty diff; files byte-identical, 71 lines)
```

**Verdict: the 0.7.0 `--help` text is byte-identical to 0.4.13** (names, choices, defaults,
descriptions). Installed parser defaults in
`.venv/lib/python3.14/site-packages/laya/train_cli.py` (lines 74–167) match the help text.
Every flag used by `train_laya.sh` is still present with the same documented semantics/defaults.
Caveat: identical help proves the *parser* is unchanged, not the internals — 0.7.0's
`finetune()` visibly does a before/after held-out evaluation pass and calibration fitting
(`laya/train.py`), which affects runtime (see §3).

### Flags used by the script (union over fast / full / epoch2)

| Flag | Used in (script value) | In 0.7.0 help? | Default (0.7.0 = 0.4.13) | Notes |
|---|---|---|---|---|
| `--data` | all modes (`data/laya_train.jsonl`) | yes, required | none (required) | path to .jsonl/.csv |
| `--eval` | all modes (`data/laya_valid.jsonl`) | yes (alias `--eval-data`) | `None` | before/after assessment set |
| `--out` | all modes (`model/laya_tsp_model`) | yes (alias `--output-dir`) | `None`; **required unless `--dry-run`** (`train_cli.py:175-176`) | all script modes pass it |
| `--base` | epoch2 only (`model/laya_tsp_model/checkpoint_epoch1`, exists on disk) | yes (alias `--model`) | `'convaiinnovations/laya'` | fast/full modes omit it → hub default applies (pre-existing behaviour, unchanged) |
| `--epochs` | fast 3 · full 4 · epoch2 1 | yes | `4` | int |
| `--micro-batch` | fast 16 · full 4 · epoch2 4 | yes | `8` | int |
| `--grad-accum` | fast 4 · full 16 · epoch2 16 | yes | `8` | int |
| `--encoder-lr` | full 5e-6 · epoch2 2e-6 (fast: omitted) | yes | `2.5e-5` | float; irrelevant in fast mode (encoder frozen) |
| `--head-lr` | full 1e-4 · epoch2 5e-5 (fast: omitted → default) | yes | `1e-4` | float |
| `--loss` | all modes (`rlcd`) | yes, choices `{soft-ce, rlcd}` | `'rlcd'` | case-sensitive choice, script value valid |
| `--label-smoothing` | all modes (`0.05`) | yes | `0.0` | documented range `[0, 1)`; 0.05 valid |
| `--shuffle-options` | all modes | yes, `store_true` | off → mapped to `("choice",)` when set (`train_cli.py:189`) | |
| `--freeze-encoder` | fast only | yes, `store_true` | off | heads-only training when set |
| `--device` | all modes (`mps`) | yes | `'auto'` (`'auto'/'cpu'/'cuda'/'mps'`) | free string → `torch.device(...)`; `mps` accepted (tiny runs confirm `device mps`) |

All three modes also set the shell env var `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` (not a CLI flag).

Script-level selectors `--epoch2`/`--resume` and `--full`/`--unfreeze` in `train_laya.sh`
lines 13–17 are shell arguments, not `laya` flags.

### Flags present in 0.7.0 help but NOT used by `train_laya.sh`

- **New in 0.7.0 (vs 0.4.13): none** — the two help files are identical.
- Present in both, unused by script: `--text-column` (default `'text'`), `--label-column`
  (`'label'`), `--question-id` (`'label'`), `--instructions` (`None`), `--target-error` (`0.10`),
  `--min-abstain-n` (`10`), `--seed` (`0`), `--max-len` (`None`), `--head-max-len` (`None`),
  `--dry-run`; plus aliases `--eval-data`, `--output-dir`, `--model`.

**No `train_laya.sh` changes are required for flag compatibility with 0.7.0.**

## 2. Dry-run

Exact command (log: `experiments/laya_upgrade/train_dryrun.log`):

```
model/.venv/bin/python -m laya.train_cli --data data/laya_train.jsonl --eval data/laya_valid.jsonl --dry-run
```

- Exit code: **0** · Duration: **17 s** (wall, `date +%s` granularity) · `--eval` accepted.
- Verbatim output (distinctive lines):

```
Fetching 5 files: 100%|██████████| 5/5 [00:00<00:00, 1562.59it/s]
dry-run: eval 5222 rows read, 5222 valid items, skipped: {}
dry-run: 46342 rows read, 46342 valid items, skipped: {}
dry-run: optimizer budget: 45942 train item(s), effective batch up to 64 (micro_batch 8 x grad_accum 8), 2872 optimizer updates over 4 epoch(s)
```

- Dataset stats: 46,342 train rows → 46,342 valid items, 0 skipped; 5,222 eval rows → 5,222 valid, 0 skipped.
- No warnings/errors. Notes: dry-run used parser defaults (micro-batch 8 × grad-accum 8,
  4 epochs) since script values weren't passed; 45,942 = 46,342 − 400 calibration holdout
  (10% split capped at 400, `TrainConfig.calib_max=400`, `calib_frac=0.1` in `laya/train.py`).
  The `Fetching 5 files` line is the HF cache fetch for the default base tokenizer files.

## 3. Tiny end-to-end training sanity (MPS) — both attempts timed out, no checkpoint

Subset creation:

```
head -n 50  data/laya_train.jsonl > experiments/laya_upgrade/train_sub50.jsonl    # 50 rows
head -n 500 data/laya_train.jsonl > experiments/laya_upgrade/train_sub500.jsonl   # 500 rows (retry)
```

Attempt 1 (50 rows), attempt 2 (500 rows) — identical flags except `--data`; mirroring script
FAST mode + `--base` as specified, time-boxed with GNU `timeout 480`:

```
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 /usr/bin/timeout 480 model/.venv/bin/python -m laya.train_cli \
  --data experiments/laya_upgrade/train_sub50.jsonl --eval data/laya_valid.jsonl \
  --out experiments/laya_upgrade/test_ckpt --epochs 1 --micro-batch 16 --grad-accum 4 \
  --freeze-encoder --loss rlcd --label-smoothing 0.05 --shuffle-options \
  --device mps --base model/laya_tsp_model/checkpoint_latest
# attempt 2: same command with train_sub500.jsonl
```

Full combined log: `experiments/laya_upgrade/train_tiny.log`. Results:

| Attempt | Exit code | Duration | Output beyond budget line |
|---|---|---|---|
| 50 rows | **124** (killed by `timeout`) | **480 s** | none |
| 500 rows (retry) | **124** (killed by `timeout`) | **480 s** | none |

Verbatim stdout/stderr (attempt 1):

```
eval items 5222 from data/laya_valid.jsonl (skipped {}, 0 overlapping training/calibration items)
train items 45, calibration items 5, eval items 5222 (data/laya_valid.jsonl), skipped {}, device mps
optimizer budget: 45 train item(s), effective batch up to 64 (micro_batch 16 x grad_accum 4), 1 optimizer updates over 1 epoch(s)
```

Attempt 2 differed only in: `train items 450, calibration items 50, ...` and
`optimizer budget: 450 train item(s), ..., 8 optimizer updates over 1 epoch(s)`.

### Where it spent the 8 minutes (source-verified, `laya/train.py:989-1130`)

`finetune()` prints the budget line (line 1115) and **immediately** runs the before-evaluation
`calibration_records(model, tok, eval_items, ...)` over all **5,222 eval items** (lines 1117–1123)
*before any training step*. `calibration_records` (lines 739–751) re-encodes each item per
batch of 16 with no progress printing; the first training-progress print
(`epoch %d/%d step %d loss ...`, line 728) was never reached. Both attempts therefore died in
the silent before-eval phase — the 50→500 row change cannot help, since the eval set (5,222)
dominates. A successful run would pay this cost **twice** (before-eval line 1120 and after-eval
line 1160), plus the tiny training/calibration itself. Concurrent MPS use by the other agent
(see header note) likely worsened it; whether it would finish uncontended within 8 min on the
full 5,222-item eval is unproven — hence "timed out", not "hung"/"failed".

Calibration-minimum context: 50 rows → 5 calibration items (< `MIN_TYPE_N=10` in
`laya/calibrate.py:44` → temperature stays 1.0 with a warning, per `train.py:791-793`; **warn,
not hard failure**, and not reached anyway). 500 rows → 50 calibration items (fits).
Neither attempt emitted any warning or error before being killed.

After each kill: no partial checkpoint — `ls experiments/laya_upgrade/test_ckpt` →
`ls: experiments/laya_upgrade/test_ckpt: No such file or directory`; no `train_cli` process left running.

## 4. Checkpoint contents / smoke-load — NOT APPLICABLE (no checkpoint produced)

Because both training attempts were killed before `save_checkpoint`, there is no
`test_ckpt/` to list: no `rl_agent_config.json`, no `train_report.json`, and the
`Agent('experiments/laya_upgrade/test_ckpt')` + `predict()` smoke-load was **not run**.
This is a missing-artifact outcome caused by the timeouts, **not** evidence of a
0.7.0 checkpoint-load incompatibility. Details in `experiments/laya_upgrade/train_smoke_load.log`.

Suggested follow-up (outside this audit's specified commands): re-run the 50-row training
when MPS is free / with a longer time-box, or (as a diagnostic deviation) point `--eval` at a
small subset — with no `--eval`, 0.7.0 falls back to scoring on the calibration slice
(`eval_mode="in_sample_calibration"`, `train.py:1095-1101`), which would reach the train loop
in seconds and produce a loadable checkpoint for the smoke test.

## 5. Summary

- **Flag audit: PASS, zero changes needed.** All 14 distinct flags used by `train_laya.sh`
  (fast/full/epoch2) exist in laya 0.7.0 with identical help text and defaults to 0.4.13
  (byte-identical `--help`); no new 0.7.0 flags to adopt.
- **Dry-run: PASS** — exit 0, 17 s, 46,342 train / 5,222 eval items, 0 skipped, no warnings.
- **Tiny training: NOT COMPLETED** — both the 50-row and 500-row spec attempts were killed at
  the 480 s time-box (exit 124) during the silent 5,222-item before-evaluation that 0.7.0 runs
  before training; no epoch/step line, no warnings, no checkpoint. Concurrent MPS use by
  another agent is a contributing factor; the before-eval bottleneck is structural for tiny runs.
- **Checkpoint load: N/A** — nothing was saved, so `rl_agent_config.json`/`train_report.json`
  inspection and the `Agent(...).predict()` smoke-load could not be performed (see
  `train_smoke_load.log`).
- Implication for real `train_laya.sh` runs: flags are compatible as-is; budget extra time for
  two full 5,222-item evaluation passes (before + after), negligible next to hours of training
  but fatal to an 8-minute-boxed tiny run that reuses the full validation file as `--eval`.

## RETRY (follow-up): small-eval tiny training — SUCCEEDED end-to-end

Retry performed 2026-12-27 ~20:0x IST. The only change vs §3: `--eval` points at a 200-row
subset instead of the full 5,222-row validation file, so 0.7.0's before-evaluation
(`laya/train.py` ~1117) finishes and training actually starts. MPS still shared with the
VegaML agent (`test_vegaml_tsp.py`, PID 96717, still running); timings indicative.

Setup commands:

```
head -n 200 data/laya_valid.jsonl > experiments/laya_upgrade/train_eval200.jsonl   # 200 rows
# experiments/laya_upgrade/train_sub500.jsonl already present (500 rows), reused as-is
```

Training command (log: `experiments/laya_upgrade/train_tiny2.log`):

```
/usr/bin/timeout 1200 model/.venv/bin/python -m laya.train_cli \
  --data experiments/laya_upgrade/train_sub500.jsonl \
  --eval experiments/laya_upgrade/train_eval200.jsonl \
  --out experiments/laya_upgrade/test_ckpt --epochs 1 --micro-batch 16 --grad-accum 4 \
  --freeze-encoder --loss rlcd --label-smoothing 0.05 --shuffle-options \
  --device mps --base model/laya_tsp_model/checkpoint_latest
```

- **Exit code 0, duration 171 s.** No calibration-minimum failure (500 rows → 50 calibration
  items fit), so the 2,000-row fallback was not needed.
- Distinctive log lines (verbatim):

```
eval items 200 from experiments/laya_upgrade/train_eval200.jsonl (skipped {}, 0 overlapping training/calibration items)
train items 450, calibration items 50, eval items 200 (experiments/laya_upgrade/train_eval200.jsonl), skipped {}, device mps
optimizer budget: 450 train item(s), effective batch up to 64 (micro_batch 16 x grad_accum 4), 8 optimizer updates over 1 epoch(s)
epoch 1/1 mean loss 0.8465
=== Evaluation (before vs after fine-tuning on 200 held-out items from experiments/laya_upgrade/train_eval200.jsonl) ===
Accuracy               0.8700         0.8650         -0.0050
Loss                   0.4267         0.4085         -0.0182
ECE                    0.0851         0.0751         -0.0100
Brier (multi-class)    0.1907         0.1888         -0.0019
Brier (top-1)          0.0887         0.0867         -0.0020
Mean Confidence        0.8202         0.8294         +0.0092
/Users/tanishkbansode/projects/TSP-Laya/model/.venv/lib/python3.14/site-packages/laya/train.py:1248: UserWarning: Conflicting schema detected for question 'next_city' across rows; keeping first seen definition.
Training complete! Model saved to experiments/laya_upgrade/test_ckpt
```

  The `UserWarning` about conflicting `next_city` schema (varying option counts across rows)
  is emitted at save time and is non-fatal; no other warnings/errors.

### Checkpoint contents (`experiments/laya_upgrade/test_ckpt`, 1.6G total)

Root is a loadable checkpoint plus a `checkpoint_latest/` duplicate from the per-epoch save:
`encoder/config.json`, `model.safetensors`, `questions.json`, `rl_agent_config.json`,
`tokenizer/{tokenizer.json, tokenizer_config.json}`, `train_report.json` (same set again
under `checkpoint_latest/`).

Extracted fields (root `rl_agent_config.json` + `train_report.json`):

- **Laya version: not recorded** — neither JSON contains any `version` key/string (no `0.7.0`).
- Epochs/training: `train_report.training` = `{epochs: 1, micro_batch: 16, grad_accum: 4,
  encoder_lr: 2.5e-05 (default; frozen), head_lr: 1e-4 (default), loss: rlcd,
  label_smoothing: 0.05, freeze_encoder: true, shuffle_options: ["choice"], seed: 0}`.
  Inherited top-level `training.{updates: 7313, epochs_completed: 1, hours: 1.96}` are carried
  verbatim from the base `checkpoint_latest` config (verified identical in base) — this run's
  own budget was 8 optimizer updates (log above).
- Calibration: choice fitted on 50 items → temperature 1.0471271276474, accuracy 0.84,
  mean confidence 0.8388, `issues: []`; abstention threshold `choice:6-10 = 0.6666`.
- Before/after (200 held-out items, `eval_mode: held_out`):
  loss 0.4267 → 0.4085 (−0.0182); accuracy 0.8700 → 0.8650 (−0.0050); ECE 0.0851 → 0.0751 (−0.0100);
  Brier 0.1907 → 0.1888; Brier-top1 0.0887 → 0.0867; mean confidence 0.8202 → 0.8294.
  (One epoch on 450 items — metrics essentially unchanged, as expected.)

`model/laya_tsp_model/` untouched: newest mtime under it is 2026-10-24 (pre-existing);
it was only read as `--base`.

### Smoke-load (`train_smoke_load2.log`) — PASS

`Agent('experiments/laya_upgrade/test_ckpt')` + one `predict(state, questions)` on the first
`data/laya_valid.jsonl` row: exit 0, total 6 s wall; load 3.11 s (`device=mps`), predict 1.22 s.

```
result_type: dict
result_keys: ['answers', 'model', 'usage']
answers_keys: ['next_city']
next_city_keys: ['action', 'answer_confidence', 'choice', 'confidence', 'probabilities', 'type']
next_city_choice: slot_1        (expected: slot_3; top prob slot_1 = 0.3661, slot_3 = 0.1538)
usage: {'input_tokens': 251, 'output_tokens': 0, 'state_tokens': 55, 'state_tokens_dropped': 0, 'truncated': False, 'truncated_questions': []}
SMOKE_LOAD_OK
```

### Retry verdict

**Training + checkpoint save + load work end-to-end on laya 0.7.0**: exit 0 in 171 s with the
200-row eval (vs >480 s timeouts with the full 5,222-row eval), valid before/after metrics
recorded, checkpoint loads on MPS and predicts. The §3 timeouts were an artifact of the
full-size eval file dominating a tiny run, not a 0.7.0 training incompatibility.
