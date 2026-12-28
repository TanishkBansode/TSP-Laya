#!/usr/bin/env python3
"""
Kaggle GPU benchmark: Laya 0.7.0 TSP 50-instance held-out suite.

Sub-benchmarks (each JSON saved to /kaggle/working/ immediately on completion):
  A. Classic fine-tuned checkpoint, backend="eager"   -> bench50_laya070_classic_eager.json
  B. Classic fine-tuned checkpoint, backend="compile"-> bench_laya070_classic_compile.json
     (5 instances first; extended to all 50 if fast enough)
  C. Base convaiinnovations/laya zero-shot            -> bench50_laya070_base_zeroshot.json
  D. VegaML 0.8B fitted (up to 5000 rows, time-adaptive) -> bench50_laya070_vegaml_fitted.json

Instance selection / feature formatting / metric formulas are copied exactly from
the repo's benchmark.py (SEED=42, VALID_FRAC=0.1, K=8, two_opt max_passes=50).
Visit: selection for --num 50 is identical to the local 0.4.13 baseline.

Hard internal deadline: GLOBAL_BUDGET_SEC from script start (push timeout is 7200s).
"""
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np

START = time.time()
GLOBAL_BUDGET_SEC = 6600  # 110 min internal cap (< 7200s push timeout)


def elapsed():
    return time.time() - START


def log(*args):
    print(f"[{elapsed():8.1f}s]", *args, flush=True)


class DeadlineExceeded(Exception):
    pass


def check_deadline(where=""):
    if elapsed() > GLOBAL_BUDGET_SEC:
        raise DeadlineExceeded(f"global budget {GLOBAL_BUDGET_SEC}s exceeded at {where} ")


# --------------------------------------------------------------------------
# Install laya==0.7.0, then import
# --------------------------------------------------------------------------
def install_laya():
    log("pip install laya==0.7.0 ...")
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "laya==0.7.0"],
        capture_output=True, text=True, timeout=1200,
    )
    tail = (r.stdout + r.stderr)[-2000:]
    log(f"pip install exit={r.returncode}")
    if tail.strip():
        log("pip output tail:", tail.replace("\n", " | ")[:1500])
    if r.returncode != 0:
        raise RuntimeError(f"pip install laya==0.7.0 failed rc={r.returncode}")


install_laya()

import laya  # noqa: E402
import torch  # noqa: E402

WORKDIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
os.makedirs(WORKDIR, exist_ok=True)

SEED = 42
VALID_FRAC = 0.1
K = 8


# --------------------------------------------------------------------------
# Benchmark logic copied from repo benchmark.py (num=50 path unchanged)
# --------------------------------------------------------------------------
def dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def tour_length(coords, tour):
    total = 0.0
    n = len(tour)
    for i in range(n):
        total += dist(coords[tour[i]], coords[tour[(i + 1) % n]])
    return total


def solve_nearest_neighbor(coords):
    n = len(coords)
    visited = [False] * n
    tour = [0]
    visited[0] = True
    for _ in range(n - 1):
        curr = tour[-1]
        best_d = float("inf")
        best_c = -1
        for j in range(n):
            if not visited[j]:
                d = dist(coords[curr], coords[j])
                if d < best_d:
                    best_d = d
                    best_c = j
        tour.append(best_c)
        visited[best_c] = True
    return tour


def two_opt(coords, tour, max_passes=50):
    """Bit-exact numpy replica of benchmark.py's two_opt (first-improvement, sweep restart).

    The pure-Python original needs ~11.4h for these 50 instances (dominated by
    X-Large tours); this version applies the identical improvement sequence
    (validated bit-identical locally on all 50 NN tours + Laya probe tours +
    random-tour stress) with the inner j-scan vectorized in float64.
    """
    t = list(tour)
    n = len(t)
    if n < 4:
        return t
    CX = np.array([c[0] for c in coords], dtype=np.float64)
    CY = np.array([c[1] for c in coords], dtype=np.float64)
    improved = True
    pass_cnt = 0
    while improved and pass_cnt < max_passes:
        improved = False
        pass_cnt += 1
        X = CX[t]
        Y = CY[t]
        for i in range(n - 1):
            j0 = i + 2
            if j0 >= n:
                break
            js = np.arange(j0, n)
            if i == 0 and js.size and js[-1] == n - 1:
                js = js[:-1]
                if js.size == 0:
                    continue
            u1x = X[i]; u1y = Y[i]
            v1x = X[i + 1]; v1y = Y[i + 1]
            u2x = X[js]; u2y = Y[js]
            jnext = js + 1
            jnext[jnext == n] = 0
            v2x = X[jnext]; v2y = Y[jnext]
            d_u1v1 = math.sqrt((u1x - v1x) * (u1x - v1x) + (u1y - v1y) * (u1y - v1y))
            curr_d = d_u1v1 + np.sqrt((u2x - v2x) * (u2x - v2x) + (u2y - v2y) * (u2y - v2y))
            new_d = (np.sqrt((u1x - u2x) * (u1x - u2x) + (u1y - u2y) * (u1y - u2y))
                     + np.sqrt((v1x - v2x) * (v1x - v2x) + (v1y - v2y) * (v1y - v2y)))
            bad = np.nonzero(new_d < curr_d - 1e-6)[0]
            if bad.size:
                j = int(js[bad[0]])
                t[i + 1:j + 1] = reversed(t[i + 1:j + 1])
                improved = True
                break
    return t


def select_stratified_instances(dataset, total_instances=50):
    rng = random.Random(SEED)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    split = int(len(indices) * (1 - VALID_FRAC))
    valid_indices = indices[split:]
    b_small, b_medium, b_large, b_xlarge = [], [], [], []
    for idx in valid_indices:
        n = len(dataset[idx]["coordinates"])
        if 20 <= n <= 50:
            b_small.append(idx)
        elif 50 < n <= 100:
            b_medium.append(idx)
        elif 100 < n <= 300:
            b_large.append(idx)
        elif n > 300:
            b_xlarge.append(idx)
    k_small = len(b_small)
    k_med = min(len(b_medium), 11)
    k_large = min(len(b_large), 18)
    k_xlarge = total_instances - (k_small + k_med + k_large)
    if k_xlarge < 0:  # only for --num < 35; num=50 identical to baseline
        excess = -k_xlarge
        k_xlarge = 0
        cut = min(excess, k_large); k_large -= cut; excess -= cut
        cut = min(excess, k_med); k_med -= cut; excess -= cut
        if excess:
            k_small = max(0, k_small - excess)
    selected = []
    selected.extend(sorted(b_small[:k_small], key=lambda i: len(dataset[i]["coordinates"])))
    selected.extend(sorted(b_medium[:k_med], key=lambda i: len(dataset[i]["coordinates"])))
    selected.extend(sorted(b_large[:k_large], key=lambda i: len(dataset[i]["coordinates"])))
    selected.extend(sorted(b_xlarge[:k_xlarge], key=lambda i: len(dataset[i]["coordinates"])))
    return selected


def solve_with_agent(agent, coords, record_fields=False):
    """benchmark.py solve_with_laya, plus per-predict timing / Vega field stats.
    Decision logic identical: argmax over probabilities of valid slots."""
    n = len(coords)
    visited = set([0])
    tour = [0]
    depot = coords[0]
    predict_ms = []
    field_stats = {
        "n_steps": 0, "abstain_true": 0, "abstain_present": 0,
        "unbound_true": 0, "unbound_present": 0,
        "route_counts": {}, "prediction_set_present": 0,
        "prediction_set_size_sum": 0, "readout_counts": {},
    }
    for step in range(n - 1):
        curr = tour[-1]
        current_coord = coords[curr]
        unvisited = [c for c in range(n) if c not in visited]
        if len(unvisited) == 1:
            tour.append(unvisited[0])
            visited.add(unvisited[0])
            break
        unvisited_coords = [coords[c] for c in unvisited]
        ctrd_x = sum(c[0] for c in unvisited_coords) / len(unvisited)
        ctrd_y = sum(c[1] for c in unvisited_coords) / len(unvisited)
        ctrd = (ctrd_x, ctrd_y)
        if step > 0:
            prev_coord = coords[tour[-2]]
            vin_x = current_coord[0] - prev_coord[0]
            vin_y = current_coord[1] - prev_coord[1]
            vin_norm = math.sqrt(vin_x * vin_x + vin_y * vin_y)
        else:
            prev_coord = None
            vin_x, vin_y, vin_norm = 0.0, 0.0, 0.0
        unvisited_dists = [(dist(current_coord, coords[c]), c) for c in unvisited]
        unvisited_dists.sort(key=lambda x: x[0])
        city_ranks = {c: r + 1 for r, (_, c) in enumerate(unvisited_dists)}
        cand_cities = [c for _, c in unvisited_dists[:K]]
        cand_dists = [dist(current_coord, coords[c]) for c in cand_cities]
        mean_cand_d = max(sum(cand_dists) / len(cand_dists), 1e-6)
        criteria = {}
        for slot_idx in range(K):
            if slot_idx < len(cand_cities):
                cand = cand_cities[slot_idx]
                c_coord = coords[cand]
                step_d = dist(current_coord, c_coord)
                ndist = step_d / mean_cand_d
                rank = city_ranks.get(cand, K + 1)
                to_ctr = dist(c_coord, ctrd)
                to_dep = dist(c_coord, depot)
                vout_x = c_coord[0] - current_coord[0]
                vout_y = c_coord[1] - current_coord[1]
                vout_norm = math.sqrt(vout_x * vout_x + vout_y * vout_y)
                if vin_norm > 1e-7 and vout_norm > 1e-7:
                    cos_val = (vin_x * vout_x + vin_y * vout_y) / (vin_norm * vout_norm)
                    cos_val = max(-1.0, min(1.0, cos_val))
                else:
                    cos_val = 0.0
                pool = [coords[o] for o in unvisited if o != cand]
                lookahead = min(dist(c_coord, p) for p in pool) if pool else 0.0
                criteria[f"slot_{slot_idx}"] = (
                    f"rank:{rank} ndist:{ndist:.2f} cos:{cos_val:.2f} dist:{step_d:.3f} "
                    f"ctr:{to_ctr:.3f} lookahead:{lookahead:.3f} depot:{to_dep:.3f}"
                )
            else:
                criteria[f"slot_{slot_idx}"] = (
                    "rank:99 ndist:99.00 cos:0.00 dist:99.000 ctr:99.000 lookahead:99.000 depot:99.000"
                )
        visited_count = len(tour)
        rem_count = len(unvisited)
        pct = (visited_count / n) * 100.0
        if prev_coord is not None:
            coord_line = (
                f"Current: ({current_coord[0]:.3f}, {current_coord[1]:.3f}) | "
                f"Prev: ({prev_coord[0]:.3f}, {prev_coord[1]:.3f}) | "
                f"Depot: ({depot[0]:.3f}, {depot[1]:.3f})"
            )
        else:
            coord_line = (
                f"Current: ({current_coord[0]:.3f}, {current_coord[1]:.3f}) | "
                f"Depot: ({depot[0]:.3f}, {depot[1]:.3f})"
            )
        state = (
            f"TSP Step {visited_count}/{n} ({pct:.1f}% visited, {rem_count} remaining)\n"
            f"{coord_line}\n"
            f"Cluster Centroid: ({ctrd[0]:.3f}, {ctrd[1]:.3f})"
        )
        questions = {
            "next_city": {
                "type": "choice",
                "instructions": "Select the globally optimal candidate slot to extend the TSP tour:",
                "criteria": criteria,
            }
        }
        t0 = time.perf_counter()
        res = agent.predict(state, questions)
        predict_ms.append((time.perf_counter() - t0) * 1000.0)
        ans = {}
        if isinstance(res, dict):
            ans = res.get("answers", {}).get("next_city", {}) or {}
        probs = ans.get("probabilities", {}) if isinstance(ans, dict) else {}
        if record_fields and isinstance(ans, dict):
            field_stats["n_steps"] += 1
            if "abstain" in ans:
                field_stats["abstain_present"] += 1
                if ans.get("abstain") is True:
                    field_stats["abstain_true"] += 1
            if "unbound" in ans:
                field_stats["unbound_present"] += 1
                if ans.get("unbound") is True:
                    field_stats["unbound_true"] += 1
            if "route" in ans:
                rk = str(ans.get("route"))
                field_stats["route_counts"][rk] = field_stats["route_counts"].get(rk, 0) + 1
            if "prediction_set" in ans:
                field_stats["prediction_set_present"] += 1
                ps = ans.get("prediction_set")
                try:
                    field_stats["prediction_set_size_sum"] += len(ps)
                except Exception:
                    pass
            if "readout" in ans:
                rk = str(ans.get("readout"))
                field_stats["readout_counts"][rk] = field_stats["readout_counts"].get(rk, 0) + 1
        valid_slots = [
            (slot, p) for slot, p in probs.items()
            if int(str(slot).replace("slot_", "")) < len(cand_cities)
        ]
        if valid_slots:
            best_slot = max(valid_slots, key=lambda x: x[1])[0]
            picked_city = cand_cities[int(str(best_slot).replace("slot_", ""))]
        else:
            picked_city = cand_cities[0]
        tour.append(picked_city)
        visited.add(picked_city)
    if record_fields:
        ps_n = field_stats["prediction_set_present"]
        field_stats["prediction_set_size_mean"] = (
            field_stats["prediction_set_size_sum"] / ps_n if ps_n else None
        )
    return tour, predict_ms, field_stats


# --------------------------------------------------------------------------
# Aggregation identical to benchmark.py
# --------------------------------------------------------------------------
def aggregate(results, total_time):
    n = len(results)
    def mean(key):
        return sum(r[key] for r in results) / n if n else None
    buckets = [
        ("Small (20-50 nodes)", lambda x: 20 <= x <= 50),
        ("Medium (51-100 nodes)", lambda x: 50 < x <= 100),
        ("Large (101-300 nodes)", lambda x: 100 < x <= 300),
        ("X-Large (301-500 nodes)", lambda x: x > 300),
    ]
    bucket_stats = []
    for label, pred in buckets:
        sub = [r for r in results if pred(r["nodes"])]
        if not sub:
            continue
        m = len(sub)
        sr = sum(1 for r in sub if r["raw_win"])
        so = sum(1 for r in sub if r["opt_win"])
        bucket_stats.append({
            "bucket": label, "count": m,
            "mean_lkh_len": sum(r["lkh_len"] for r in sub) / m,
            "mean_laya_len": sum(r["laya_len"] for r in sub) / m,
            "mean_laya_gap": sum(r["laya_gap"] for r in sub) / m,
            "mean_nn_len": sum(r["nn_len"] for r in sub) / m,
            "mean_nn_gap": sum(r["nn_gap"] for r in sub) / m,
            "mean_laya_opt_len": sum(r["laya_opt_len"] for r in sub) / m,
            "mean_laya_opt_gap": sum(r["laya_opt_gap"] for r in sub) / m,
            "mean_nn_opt_len": sum(r["nn_opt_len"] for r in sub) / m,
            "mean_nn_opt_gap": sum(r["nn_opt_gap"] for r in sub) / m,
            "raw_wins": sr, "raw_win_rate": sr / m * 100.0,
            "opt_wins": so, "opt_win_rate": so / m * 100.0,
        })
    total_raw_wins = sum(1 for r in results if r["raw_win"])
    total_opt_wins = sum(1 for r in results if r["opt_win"])
    all_ms = [ms for r in results for ms in r.get("predict_ms_all", [])]
    return {
        "total_instances": n,
        "total_time_sec": total_time,
        "mean_lkh_len": mean("lkh_len"),
        "mean_laya_raw_len": mean("laya_len"),
        "mean_nn_raw_len": mean("nn_len"),
        "mean_laya_opt_len": mean("laya_opt_len"),
        "mean_nn_opt_len": mean("nn_opt_len"),
        "mean_laya_raw_gap": mean("laya_gap"),
        "mean_nn_raw_gap": mean("nn_gap"),
        "mean_laya_opt_gap": mean("laya_opt_gap"),
        "mean_nn_opt_gap": mean("nn_opt_gap"),
        "raw_win_rate": (total_raw_wins / n * 100.0) if n else None,
        "opt_win_rate": (total_opt_wins / n * 100.0) if n else None,
        "total_raw_wins": total_raw_wins,
        "total_opt_wins": total_opt_wins,
        "predict_ms_median_all": statistics.median(all_ms) if all_ms else None,
        "predict_ms_mean_all": statistics.mean(all_ms) if all_ms else None,
        "n_predict_total": len(all_ms),
        "bucket_stats": bucket_stats,
        "instance_results": results,
    }


# NN cache: identical tours/lengths reused across sub-benchmarks (timings from first compute)
NN_CACHE = {}


def nn_for(inst_id, coords):
    if inst_id in NN_CACHE:
        c = dict(NN_CACHE[inst_id])
        c["nn_time"] = None
        return c
    t0 = time.time()
    nn_tour = solve_nearest_neighbor(coords)
    nn_len = tour_length(coords, nn_tour)
    nn_opt_len = tour_length(coords, two_opt(coords, nn_tour))
    c = {"nn_len": nn_len, "nn_opt_len": nn_opt_len, "nn_time": time.time() - t0}
    NN_CACHE[inst_id] = dict(c)
    return c


def run_instances(agent, dataset, indices, label, record_fields=False, progress=None):
    results = []
    for row_idx, inst_id in enumerate(indices, 1):
        check_deadline(f"{label} instance {inst_id}")
        inst = dataset[inst_id]
        coords, lkh_tour = inst["coordinates"], inst["tour"]
        n = len(coords)
        lkh_len = tour_length(coords, lkh_tour)
        nn = nn_for(inst_id, coords)
        t_l0 = time.time()
        tour, predict_ms, field_stats = solve_with_agent(agent, coords, record_fields=record_fields)
        laya_len = tour_length(coords, tour)
        laya_opt_len = tour_length(coords, two_opt(coords, tour))
        t_laya = time.time() - t_l0
        entry = {
            "index": row_idx, "instance_id": inst_id, "nodes": n,
            "lkh_len": lkh_len, "laya_len": laya_len,
            "laya_gap": (laya_len - lkh_len) / lkh_len * 100.0,
            "nn_len": nn["nn_len"], "nn_gap": (nn["nn_len"] - lkh_len) / lkh_len * 100.0,
            "laya_opt_len": laya_opt_len,
            "laya_opt_gap": (laya_opt_len - lkh_len) / lkh_len * 100.0,
            "nn_opt_len": nn["nn_opt_len"],
            "nn_opt_gap": (nn["nn_opt_len"] - lkh_len) / lkh_len * 100.0,
            "raw_win": bool(laya_len < nn["nn_len"]),
            "opt_win": bool(laya_opt_len < nn["nn_opt_len"]),
            "laya_time": t_laya, "nn_time": nn["nn_time"],
            "n_predict": len(predict_ms),
            "predict_ms_median": statistics.median(predict_ms) if predict_ms else None,
            "predict_ms_mean": statistics.mean(predict_ms) if predict_ms else None,
            "predict_ms_all": predict_ms,
            "tour": tour,
        }
        if record_fields:
            entry["field_stats"] = field_stats
        results.append(entry)
        med = entry["predict_ms_median"]
        log(f"[{label}] {row_idx}/{len(indices)} #{inst_id} n={n} raw={laya_len:.4f} "
            f"gap={entry['laya_gap']:+.2f}% +2opt={laya_opt_len:.4f} "
            f"pred_med={'%.1fms' % med if med is not None else 'n/a'}")
        if progress is not None and row_idx % 10 == 0:
            try:
                progress(results)
            except Exception as e:
                log("progress save failed:", type(e).__name__, e)
    return results


def agent_info(agent, model_path, backend_req, extra=None):
    def safe(fn):
        try:
            return fn()
        except Exception as e:
            return f"unavailable ({type(e).__name__}: {e})"
    info = {
        "laya_version": getattr(laya, "__version__", None),
        "device": safe(lambda: str(agent.device)),
        "dtype": safe(lambda: str(agent.dtype)),
        "dtype_for_1": safe(lambda: str(agent.dtype_for(1))),
        "backend_requested": backend_req,
        "backend": safe(lambda: str(agent.backend)) if hasattr(agent, "backend") else None,
        "model_path": model_path,
        "agent_class": type(agent).__name__,
    }
    if extra:
        info.update(extra)
    return info


def machine_info():
    info = {"python": sys.version.split()[0], "platform": sys.platform,
            "torch_version": getattr(torch, "__version__", None),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "gpus": []}
    try:
        import vegaml
        info["vegaml_version"] = getattr(vegaml, "__version__", None)
    except Exception as e:
        info["vegaml_version"] = f"import failed: {type(e).__name__}: {e}"
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["gpus"].append({"index": i, "name": p.name,
                                 "total_vram_gb": round(p.total_memory / 1e9, 2)})
    return info


MACHINE = None


def save_report(filename, label, info, results, complete, total_time, extra=None, error=None):
    agg = aggregate(results, total_time) if results else {"total_instances": 0, "instance_results": []}
    report = {
        "benchmark": label,
        "complete": complete,
        "error": error,
        "machine": MACHINE,
        "started_at_unix": START,
        "finished_at_unix": time.time(),
        "elapsed_sec_at_save": elapsed(),
    }
    report.update(info or {})
    report.update(agg)
    if extra:
        report["extra"] = extra
    path = os.path.join(WORKDIR, filename)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp, path)
    log(f"SAVED {path} instances={agg.get('total_instances')} complete={complete} "
        f"mean_raw_gap={agg.get('mean_laya_raw_gap')} predict_median_ms={agg.get('predict_ms_median_all')}")
    return report


def save_error(filename, label, info, results, exc, extra=None):
    err = f"{type(exc).__name__}: {exc}\n" + "".join(traceback.format_exception(exc))[-4000:]
    return save_report(filename, label, info, results, False,
                       (results and 0) or 0.0, extra=extra, error=err[:4000])


# --------------------------------------------------------------------------
# Input discovery under /kaggle/input
# --------------------------------------------------------------------------
def find_inputs(roots=("/kaggle/input", "/kaggle/input/datasets")):
    ckpt = dataset_path = train_path = None
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if ckpt is None and os.path.basename(dirpath) == "checkpoint_latest" \
                    and "model.safetensors" in filenames:
                ckpt = dirpath
            # filename is unique across inputs; dirpath is .../tsp-laya-ckpt-0413/data
            if "tsp_dataset_1000.json" in filenames:
                cand = os.path.join(dirpath, "tsp_dataset_1000.json")
                if dataset_path is None or "tsp-laya-ckpt" in cand:
                    dataset_path = cand
            if "laya_train.jsonl" in filenames:
                cand = os.path.join(dirpath, "laya_train.jsonl")
                # prefer the tsp-lays dataset copy
                if train_path is None or "tsp-lays" in cand:
                    train_path = cand
        if ckpt and dataset_path and train_path:
            break
    log(f"inputs: checkpoint={ckpt} tsp_dataset={dataset_path} laya_train={train_path}")
    if dataset_path is None:
        # debugging aid: list json files actually present under the roots
        found = []
        for root in roots:
            if os.path.isdir(root):
                for dirpath, dirnames, filenames in os.walk(root):
                    for fn in filenames:
                        if fn.endswith(".json") and "tsp" in fn.lower():
                            found.append(os.path.join(dirpath, fn))
        log("tsp-like json files found:", found[:20])
    return ckpt, dataset_path, train_path


def remaining():
    return GLOBAL_BUDGET_SEC - elapsed()


# --------------------------------------------------------------------------
def main():
    global MACHINE
    MACHINE = machine_info()
    log("machine:", json.dumps(MACHINE))
    log(f"laya={getattr(laya, '__version__', None)} torch={torch.__version__} "
        f"cuda={torch.cuda.is_available()} budget={GLOBAL_BUDGET_SEC}s")

    from laya.agent import Agent

    ckpt_path, dataset_path, train_path = find_inputs()
    if not dataset_path:
        raise RuntimeError("tsp_dataset_1000.json not found under /kaggle/input")
    with open(dataset_path) as f:
        dataset = json.load(f)
    selected = select_stratified_instances(dataset, 50)
    log(f"selected {len(selected)} instances: {selected}")
    log(f"nodes: {[len(dataset[i]['coordinates']) for i in selected]}")

    # ---------------- A. Classic eager, 50 ----------------
    agent = None
    results = []
    info = {}
    t_b = time.time()
    try:
        t0 = time.time()
        agent = Agent(ckpt_path, backend="eager")
        load_sec = time.time() - t0
        info = agent_info(agent, str(ckpt_path), "eager", {"load_sec": load_sec})
        log("A agent:", info)
        t_b = time.time()

        def progress_a(rs):
            save_report("bench50_laya070_classic_eager.json", "classic_eager_50", info,
                        rs, False, time.time() - t_b, error="in progress (incremental save)")
        results = run_instances(agent, dataset, selected, "A-eager", progress=progress_a)
        save_report("bench50_laya070_classic_eager.json", "classic_eager_50", info,
                    results, True, time.time() - t_b)
    except DeadlineExceeded as e:
        log("A deadline:", e)
        save_report("bench50_laya070_classic_eager.json", "classic_eager_50", info,
                    results, False, time.time() - t_b, error=f"deadline: {e}")
        raise
    except Exception as e:
        log("A FAILED:", type(e).__name__, e)
        save_error("bench50_laya070_classic_eager.json", "classic_eager_50", info, results, e)
    finally:
        del agent
        agent = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------- B. Classic compile, 5 -> 50 ----------------
    if remaining() > 900:
        agent = None
        results_b = []
        info_b = {}
        t_b = time.time()
        try:
            t0 = time.time()
            agent = Agent(ckpt_path, backend="compile")
            load_sec = time.time() - t0
            info_b = agent_info(agent, str(ckpt_path), "compile", {"load_sec": load_sec})
            log("B agent:", info_b)
            results_b = run_instances(agent, dataset, selected[:5], "B-compile")
            meds5 = [r["predict_ms_median"] for r in results_b if r["predict_ms_median"] is not None]
            med5 = statistics.median(meds5) if meds5 else None
            save_report("bench_laya070_classic_compile.json", "classic_compile", info_b,
                        results_b, False, time.time() - t_b,
                        extra={"stage": "first5", "predict_ms_median_first5": med5})
            if med5 is not None and med5 <= 600 and remaining() > 5400:
                log(f"B fast enough (median {med5:.1f}ms), extending to all 50")
                rest = run_instances(agent, dataset, selected[5:], "B-compile")
                # reindex rows 6..50
                for i, r in enumerate(rest, start=6):
                    r["index"] = i
                results_b = results_b + rest
                save_report("bench_laya070_classic_compile.json", "classic_compile", info_b,
                            results_b, True, time.time() - t_b,
                            extra={"stage": "full50", "predict_ms_median_first5": med5})
            else:
                log(f"B staying at 5 instances (median5={med5}, remaining={remaining():.0f}s)")
        except DeadlineExceeded as e:
            log("B deadline:", e)
            save_report("bench_laya070_classic_compile.json", "classic_compile", info_b,
                        results_b, False, time.time() - t_b, error=str(e))
        except Exception as e:
            log("B FAILED:", type(e).__name__, e)
            save_error("bench_laya070_classic_compile.json", "classic_compile", info_b, results_b, e)
        finally:
            del agent
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        log("B skipped: insufficient remaining budget")

    # ---------------- C. Base zero-shot, 50 ----------------
    if remaining() > 900:
        agent = None
        results_c = []
        info_c = {}
        t_b = time.time()
        try:
            t0 = time.time()
            agent = Agent("convaiinnovations/laya", backend="eager")
            load_sec = time.time() - t0
            info_c = agent_info(agent, "convaiinnovations/laya", "eager", {"load_sec": load_sec})
            log("C agent:", info_c)

            def progress_c(rs):
                save_report("bench50_laya070_base_zeroshot.json", "base_zeroshot_50", info_c,
                            rs, False, time.time() - t_b, error="in progress (incremental save)")
            results_c = run_instances(agent, dataset, selected, "C-base", progress=progress_c)
            save_report("bench50_laya070_base_zeroshot.json", "base_zeroshot_50", info_c,
                        results_c, True, time.time() - t_b)
        except DeadlineExceeded as e:
            log("C deadline:", e)
            save_report("bench50_laya070_base_zeroshot.json", "base_zeroshot_50", info_c,
                        results_c, False, time.time() - t_b, error=str(e))
        except Exception as e:
            log("C FAILED:", type(e).__name__, e)
            save_error("bench50_laya070_base_zeroshot.json", "base_zeroshot_50", info_c, results_c, e)
        finally:
            del agent
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        log("C skipped: insufficient remaining budget")

    # ---------------- D. VegaML fitted, 50 ----------------
    if remaining() > 1200 and train_path:
        agent = None
        results_d = []
        info_d = {}
        fit_extra = {}
        t_b = time.time()
        try:
            t0 = time.time()
            agent = Agent(vegaml=True)
            load_sec = time.time() - t0
            info_d = agent_info(agent, "vegaml=True (0.8B default reader)", "vegaml",
                                {"load_sec": load_sec})
            log("D agent:", info_d)
            # load + shuffle train rows
            rows = []
            with open(train_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
            rng = random.Random(SEED)
            rng.shuffle(rows)
            log(f"D train rows loaded: {len(rows)} from {train_path}")
            # probe predict cost on 10 rows to size the fit
            probe_ms = []
            for r in rows[:10]:
                tp = time.perf_counter()
                agent.predict(r["state"], r["questions"])
                probe_ms.append((time.perf_counter() - tp) * 1000.0)
            probe_med = statistics.median(probe_ms)
            per_row_est_sec = (probe_med / 1000.0) * 3.0  # fit makes multiple passes (folds+calib)
            fit_cap = 1500.0  # 25 min instruction cap
            if per_row_est_sec * 5000 <= fit_cap:
                n_fit = 5000
            elif per_row_est_sec * 2000 <= fit_cap:
                n_fit = 2000
            else:
                n_fit = 1000
            fit_extra = {"probe_predict_ms_median": probe_med, "per_row_est_sec": per_row_est_sec,
                         "n_fit": n_fit, "fit_cap_sec": fit_cap,
                         "key_format": "expected (native laya_train rows)"}
            log("D fit sizing:", fit_extra)
            if remaining() < 1500:
                raise RuntimeError(f"insufficient budget before fit: remaining={remaining():.0f}s")
            t_fit = time.time()
            fit_ret = agent.fit(rows[:n_fit])
            fit_sec = time.time() - t_fit
            fit_extra["fit_sec"] = fit_sec
            try:
                fit_extra["fit_return_keys"] = sorted(fit_ret.keys()) if isinstance(fit_ret, dict) else str(type(fit_ret))
                fit_extra["fit_return_trunc"] = str(fit_ret)[:2000]
            except Exception:
                pass
            log(f"D fit done n={n_fit} in {fit_sec:.1f}s")
            info_d.update(agent_info(agent, info_d.get("model_path"), "vegaml",
                                     {"load_sec": load_sec, "fit_sec": fit_sec, "n_fit": n_fit}))
            def progress_d(rs):
                save_report("bench50_laya070_vegaml_fitted.json", "vegaml_fitted_50", info_d,
                            rs, False, time.time() - t_b, extra=fit_extra,
                            error="in progress (incremental save)")
            results_d = run_instances(agent, dataset, selected, "D-vegaml",
                                       record_fields=True, progress=progress_d)
            # overall vega field aggregates
            tot = {"n_steps": 0, "abstain_true": 0, "abstain_present": 0,
                   "unbound_true": 0, "unbound_present": 0, "route_counts": {},
                   "prediction_set_present": 0, "prediction_set_size_sum": 0, "readout_counts": {}}
            for r in results_d:
                fs = r.get("field_stats", {})
                for k in ("n_steps", "abstain_true", "abstain_present", "unbound_true",
                          "unbound_present", "prediction_set_present", "prediction_set_size_sum"):
                    tot[k] = tot.get(k, 0) + (fs.get(k, 0) or 0)
                for src, dst in (("route_counts", "route_counts"), ("readout_counts", "readout_counts")):
                    for kk, vv in (fs.get(src) or {}).items():
                        tot[dst][kk] = tot[dst].get(kk, 0) + vv
            tot["prediction_set_size_mean"] = (
                tot["prediction_set_size_sum"] / tot["prediction_set_present"]
                if tot["prediction_set_present"] else None)
            fit_extra["overall_field_stats"] = tot
            save_report("bench50_laya070_vegaml_fitted.json", "vegaml_fitted_50", info_d,
                        results_d, True, time.time() - t_b, extra=fit_extra)
        except DeadlineExceeded as e:
            log("D deadline:", e)
            save_report("bench50_laya070_vegaml_fitted.json", "vegaml_fitted_50", info_d,
                        results_d, False, time.time() - t_b, extra=fit_extra, error=str(e))
        except Exception as e:
            log("D FAILED:", type(e).__name__, e)
            save_error("bench50_laya070_vegaml_fitted.json", "vegaml_fitted_50", info_d,
                       results_d, e, extra=fit_extra)
        finally:
            del agent
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        log(f"D skipped: remaining={remaining():.0f}s train_path={train_path}")

    log(f"DONE elapsed={elapsed():.1f}s remaining_budget={remaining():.1f}s")
    log("files:", sorted(os.listdir(WORKDIR)))


if __name__ == "__main__":
    main()
