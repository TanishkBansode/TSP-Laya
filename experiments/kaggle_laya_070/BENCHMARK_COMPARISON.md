# TSP Benchmark Comparison — Laya 0.4.13 (MPS) vs Laya 0.7.0 (Kaggle CUDA)

Baseline: `benchmark_results_batch50.json` (n=50, total_time=40977.78429698944s). Same 50 stratified held-out instances (SEED=42, VALID_FRAC=0.1) and metric formulas for all rows.

## Environment stamps (from Kaggle JSONs)

- **Laya 0.7.0 Fine-Tuned (CUDA eager)**: laya=0.7.0 vegaml=0.20.8 torch=2.11.0+cu130 device=cuda dtype=torch.float16 dtype_for(1)=torch.float16 backend=eager load_sec=168.905 GPUs=[Tesla T4 15.64GB, Tesla T4 15.64GB] complete=True instances_computed=50
- **Laya 0.7.0 Fine-Tuned (CUDA compile)**: laya=0.7.0 vegaml=0.20.8 torch=2.11.0+cu130 device=cuda dtype=torch.float16 dtype_for(1)=torch.float16 backend=compile load_sec=170.973 GPUs=[Tesla T4 15.64GB, Tesla T4 15.64GB] complete=True instances_computed=50
- **Laya 0.7.0 Base Zero-Shot (CUDA)**: laya=0.7.0 vegaml=0.20.8 torch=2.11.0+cu130 device=cuda dtype=torch.float16 dtype_for(1)=torch.float16 backend=eager load_sec=7.790 GPUs=[Tesla T4 15.64GB, Tesla T4 15.64GB] complete=True instances_computed=50
- **Laya 0.7.0 VegaML 0.8B Fitted (CUDA)**: laya=0.7.0 vegaml=0.20.8 torch=2.11.0+cu130 device=cuda dtype=unavailable (AttributeError: 'VegaAgent' object has no attribute 'dtype') dtype_for(1)=torch.float32 backend=None load_sec=16.197 GPUs=[Tesla T4 15.64GB, Tesla T4 15.64GB] complete=True instances_computed=50

## Aggregate (all instances computed)

| Method | n | Mean LKH | Raw Len | Raw Gap % | +2-Opt Len | +2-Opt Gap % | Win Raw vs NN | Win +2Opt vs NN | Total Runtime (s) | Median ms/decision |
|---|---|---|---|---|---|---|---|---|---|---|
| Laya 0.4.13 Fine-Tuned (MPS baseline) | 50 | 10.395 | 12.972 | +23.78% | 11.754 | +10.88% | 26/50 (52.0%) | 28/50 (56.0%) | 40977.8 | n/a |
| Laya 0.7.0 Fine-Tuned (CUDA eager) | 50 | 10.395 | 12.972 | +23.78% | 11.755 | +10.89% | 26/50 (52.0%) | 28/50 (56.0%) | 377.6 | 33.4 |
| Laya 0.7.0 Fine-Tuned (CUDA compile) | 50 | 10.395 | 12.974 | +23.81% | 11.756 | +10.91% | 26/50 (52.0%) | 28/50 (56.0%) | 486.3 | 28.3 |
| Laya 0.7.0 Base Zero-Shot (CUDA) | 50 | 10.395 | 13.756 | +32.20% | 12.093 | +13.78% | 8/50 (16.0%) | 16/50 (32.0%) | 382.3 | 33.7 |
| Laya 0.7.0 VegaML 0.8B Fitted (CUDA) | 50 | 10.395 | 13.181 | +25.78% | 11.859 | +11.76% | 3/50 (6.0%) | 6/50 (12.0%) | 1842.1 | 86.7 |
| Nearest Neighbor | 50 | 10.395 | 13.100 | +25.19% | 11.838 | +11.57% | — | — | 8.6 (NN only, from baseline) | n/a |

Notes per method:
- **Laya 0.4.13 Fine-Tuned (MPS baseline)**: Local MPS run (0.4.13). Per-step ms not recorded in baseline JSON (~102ms measured in upgrade probe).
- **Laya 0.7.0 Fine-Tuned (CUDA eager)**: laya=0.7.0; device=cuda
- **Laya 0.7.0 Fine-Tuned (CUDA compile)**: laya=0.7.0; device=cuda; extra: {"stage": "full50", "predict_ms_median_first5": 28.620980000027885}
- **Laya 0.7.0 Base Zero-Shot (CUDA)**: laya=0.7.0; device=cuda
- **Laya 0.7.0 VegaML 0.8B Fitted (CUDA)**: laya=0.7.0; device=cuda; extra: {"probe_predict_ms_median": 91.46426749998682, "per_row_est_sec": 0.27439280249996045, "n_fit": 5000, "fit_cap_sec": 1500.0, "key_format": "expected (native laya_train rows)", "fit_sec": 864.7823452949524, "fit_return_keys": ["calibration", "heads", "kept", "n_calibrate", "n_fit", "n_rows", "serving"], "fit_return_trunc": "{'heads': {'next_city': {'fitted': True, 'examples': 3750, 'cv_accuracy': 0.7818666666666667, 'engine_accuracy': 0.09786666666666667, 'chance': 0.125, 'at_or_below_chance': Fa

## Per-scale bucket breakdown (Raw Gap % / +2-Opt Gap %, wins)

### Small (20-50)

| Method | n | Mean LKH | Raw Len | Raw Gap % | +2-Opt Len | +2-Opt Gap % | Raw Win % | +2Opt Win % |
|---|---|---|---|---|---|---|---|---|
| Laya 0.4.13 Fine-Tuned (MPS baseline) | 6 | 4.936 | 5.689 | +14.94% | 5.096 | +3.31% | 50.0 | 50.0 |
| Laya 0.7.0 Fine-Tuned (CUDA eager) | 6 | 4.936 | 5.689 | +14.94% | 5.096 | +3.31% | 50.0 | 50.0 |
| Laya 0.7.0 Fine-Tuned (CUDA compile) | 6 | 4.936 | 5.689 | +14.94% | 5.096 | +3.31% | 50.0 | 50.0 |
| Laya 0.7.0 Base Zero-Shot (CUDA) | 6 | 4.936 | 6.509 | +32.07% | 5.155 | +4.60% | 0.0 | 50.0 |
| Laya 0.7.0 VegaML 0.8B Fitted (CUDA) | 6 | 4.936 | 5.783 | +17.06% | 5.132 | +4.03% | 0.0 | 0.0 |
| Nearest Neighbor | 6 | 4.936 | 5.783 | +17.06% | 5.132 | +4.03% | — | — |

### Medium (51-100)

| Method | n | Mean LKH | Raw Len | Raw Gap % | +2-Opt Len | +2-Opt Gap % | Raw Win % | +2Opt Win % |
|---|---|---|---|---|---|---|---|---|
| Laya 0.4.13 Fine-Tuned (MPS baseline) | 11 | 6.927 | 8.657 | +24.70% | 7.227 | +4.27% | 63.6 | 54.5 |
| Laya 0.7.0 Fine-Tuned (CUDA eager) | 11 | 6.927 | 8.657 | +24.70% | 7.227 | +4.27% | 63.6 | 54.5 |
| Laya 0.7.0 Fine-Tuned (CUDA compile) | 11 | 6.927 | 8.668 | +24.85% | 7.235 | +4.38% | 63.6 | 54.5 |
| Laya 0.7.0 Base Zero-Shot (CUDA) | 11 | 6.927 | 9.284 | +33.77% | 7.362 | +6.14% | 36.4 | 36.4 |
| Laya 0.7.0 VegaML 0.8B Fitted (CUDA) | 11 | 6.927 | 8.755 | +26.44% | 7.257 | +4.68% | 0.0 | 0.0 |
| Nearest Neighbor | 11 | 6.927 | 8.755 | +26.44% | 7.257 | +4.68% | — | — |

### Large (101-300)

| Method | n | Mean LKH | Raw Len | Raw Gap % | +2-Opt Len | +2-Opt Gap % | Raw Win % | +2Opt Win % |
|---|---|---|---|---|---|---|---|---|
| Laya 0.4.13 Fine-Tuned (MPS baseline) | 18 | 10.684 | 13.154 | +23.11% | 11.763 | +9.95% | 50.0 | 61.1 |
| Laya 0.7.0 Fine-Tuned (CUDA eager) | 18 | 10.684 | 13.154 | +23.11% | 11.765 | +9.97% | 50.0 | 61.1 |
| Laya 0.7.0 Fine-Tuned (CUDA compile) | 18 | 10.684 | 13.154 | +23.11% | 11.763 | +9.95% | 50.0 | 61.1 |
| Laya 0.7.0 Base Zero-Shot (CUDA) | 18 | 10.684 | 13.984 | +30.53% | 12.327 | +14.68% | 16.7 | 27.8 |
| Laya 0.7.0 VegaML 0.8B Fitted (CUDA) | 18 | 10.684 | 13.350 | +25.03% | 11.947 | +11.45% | 5.6 | 5.6 |
| Nearest Neighbor | 18 | 10.684 | 13.279 | +24.43% | 11.875 | +10.85% | — | — |

### X-Large (301-500)

| Method | n | Mean LKH | Raw Len | Raw Gap % | +2-Opt Len | +2-Opt Gap % | Raw Win % | +2Opt Win % |
|---|---|---|---|---|---|---|---|---|
| Laya 0.4.13 Fine-Tuned (MPS baseline) | 15 | 14.775 | 18.831 | +27.43% | 17.727 | +19.88% | 46.7 | 53.3 |
| Laya 0.7.0 Fine-Tuned (CUDA eager) | 15 | 14.775 | 18.831 | +27.43% | 17.727 | +19.88% | 46.7 | 53.3 |
| Laya 0.7.0 Fine-Tuned (CUDA compile) | 15 | 14.775 | 18.831 | +27.43% | 17.727 | +19.87% | 46.7 | 53.3 |
| Laya 0.7.0 Base Zero-Shot (CUDA) | 15 | 14.775 | 19.661 | +33.11% | 18.058 | +21.99% | 6.7 | 26.7 |
| Laya 0.7.0 VegaML 0.8B Fitted (CUDA) | 15 | 14.775 | 19.183 | +29.68% | 17.819 | +20.40% | 13.3 | 33.3 |
| Nearest Neighbor | 15 | 14.775 | 18.999 | +28.46% | 17.836 | +20.51% | — | — |

## Exact parity: 0.4.13 MPS vs Laya 0.7.0 CUDA eager

- Instances compared: 50
- Raw tour-length deltas > 1e-6: **1** (max |Δ| = 5.128e-03)
- +2-Opt tour-length deltas > 1e-6: **1** (max |Δ| = 3.477e-02)

| Instance | Nodes | Base Raw | New Raw | Δ Raw | Base +2Opt | New +2Opt | Δ +2Opt |
|---|---|---|---|---|---|---|---|
| #643 | 275 | 15.025642 | 15.030770 | +5.13e-03 | 13.472505 | 13.507278 | +3.48e-02 |

## Exact parity: 0.4.13 MPS vs Laya 0.7.0 CUDA compile

- Instances compared: 50
- Raw tour-length deltas > 1e-6: **2** (max |Δ| = 1.234e-01)
- +2-Opt tour-length deltas > 1e-6: **2** (max |Δ| = 9.077e-02)

| Instance | Nodes | Base Raw | New Raw | Δ Raw | Base +2Opt | New +2Opt | Δ +2Opt |
|---|---|---|---|---|---|---|---|
| #44 | 87 | 8.233739 | 8.357105 | +1.23e-01 | 7.614714 | 7.705483 | +9.08e-02 |
| #46 | 477 | 21.080608 | 21.075418 | -5.19e-03 | 20.104901 | 20.099711 | -5.19e-03 |

## Interpretation notes (added after generation; numbers above are script-computed)

- **Runtime comparability**: the baseline's 40,977.8 s is dominated by the pure-Python 2-Opt in
  `benchmark.py` (~11.4 h total, mostly X-Large tours). The Kaggle kernel uses a bit-exact
  numpy 2-Opt (validated: identical tours/lengths vs the pure implementation), so CUDA
  "Total Runtime" rows are *not* like-for-like with the baseline row — use Median ms/decision
  for speed comparisons (baseline per-step ms was not recorded; locally measured ≈102 ms MPS).
  Within the Kaggle rows: eager total (377.6 s) excludes agent load, compile total (486.3 s)
  includes its 171.0 s load+compile-warmup (eval-only ≈315 s), base total (382.3 s) excludes
  load, and VegaML total (1,842.1 s) includes load (16.2 s) + fit (864.8 s) + eval (≈961 s).
  Classic load_sec ≈169–171 s on CUDA in this run reflects first-load CUDA warmup (the
  third agent load, base, took 7.8 s), not checkpoint size.
- **Parity**: CUDA-eager reproduces the MPS 0.4.13 lengths on 49/50 instances exactly
  (only #643 differs, Δraw +0.005 / Δopt +0.035 — fp16-CUDA vs fp32-MPS rounding on a
  near-tie decision). CUDA-compile differs from eager tours on #44, #46, #643, and from the
  MPS baseline lengths on #44 (Δraw +0.123) and #46 (Δraw −0.005). Aggregate gaps move by
  ≤0.03 pp (eager) / ≤0.03 pp (compile) — no systematic regression from version or backend.
- **CUDA precision**: on CUDA, `dtype_for(1)=float16` (vs MPS fp32 below the 5-row AMP
  threshold), which is part of why CUDA eager runs at 33.4 ms/decision vs ~102 ms on MPS.
  Compile adds −15% median step time (28.3 ms) at equal quality.
- **Base zero-shot (0.7.0)**: raw gap +32.20% / +2-opt +13.78%, raw win rate vs NN only 16% —
  the non-fine-tuned model is much worse than NN raw (NN +25.19%) and fine-tuning is worth
  ≈8.4 pp raw gap. (This is the data behind the missing `base_laya_results_batch50.json`.)
- **VegaML fitted (5,000 rows)**: fit CV accuracy 0.782 (engine 0.098), yet its tours are
  **exactly the NN tour on 37/50 instances** (all Small/Medium buckets identical to NN).
  For reference, the trivial always-pick-rank-1 (nearest) rule alone scores 83.6% slot
  accuracy on `laya_valid` (83.2% on the kernel's shuffled 5,000-row train sample) — *above*
  the fitted head's CV accuracy. The head substantially collapsed to replicating the
  nearest-neighbor heuristic, deviating on 13 instances where it usually does worse
  (raw win rate vs NN 6%). Field stats over 10,754 steps: `abstain` true 0 times,
  `unbound` true 0 times, `route` auto 9,006 / review 1,748, mean `prediction_set` size 1.17,
  readout `ttt` 100%. Median 86.7 ms/step (fp32 reader on CUDA).
- **Chart**: `laya_0413_vs_070_comparison.png` (aggregate raw/+2-opt gaps). Baseline PNG
  `assets/laya_ft_vs_nonft_comparison.png` untouched.

## VegaML extra info (from kernel JSON)

```json
{
  "probe_predict_ms_median": 91.46426749998682,
  "per_row_est_sec": 0.27439280249996045,
  "n_fit": 5000,
  "fit_cap_sec": 1500.0,
  "key_format": "expected (native laya_train rows)",
  "fit_sec": 864.7823452949524,
  "fit_return_keys": [
    "calibration",
    "heads",
    "kept",
    "n_calibrate",
    "n_fit",
    "n_rows",
    "serving"
  ],
  "fit_return_trunc": "{'heads': {'next_city': {'fitted': True, 'examples': 3750, 'cv_accuracy': 0.7818666666666667, 'engine_accuracy': 0.09786666666666667, 'chance': 0.125, 'at_or_below_chance': False, 'used_by_auto': True}}, 'n_rows': 5000, 'n_fit': 3750, 'n_calibrate': 1250, 'serving': ['next_city'], 'kept': ['next_city'], 'calibration': {'questions': {'next_city': {'temperature': 0.9093, 'qhat': 0.913724, 'ece_before': 0.0968, 'ece_after': 0.0807, 'examples': 1250}}, 'target_precision': 0.95, 'alpha': 0.1, 'n_rows': 1250, 'band': {'next_city': None}, 'band_unreachable': ['next_city']}}",
  "overall_field_stats": {
    "n_steps": 10754,
    "abstain_true": 0,
    "abstain_present": 10754,
    "unbound_true": 0,
    "unbound_present": 10754,
    "route_counts": {
      "auto": 9006,
      "review": 1748
    },
    "prediction_set_present": 10754,
    "prediction_set_size_sum": 12624,
    "readout_counts": {
      "ttt": 10754
    },
    "prediction_set_size_mean": 1.1738887855681608
  }
}
```
