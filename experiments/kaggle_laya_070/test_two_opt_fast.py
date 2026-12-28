#!/usr/bin/env python3
"""Validate two_opt_fast (numpy, bit-exact replica) against benchmark.py's pure-Python two_opt.

Equality must be EXACT (identical tour lists and lengths) because the Kaggle kernel's
+2-Opt numbers are compared against the 0.4.13 baseline's pure-Python results.
"""
import importlib.util
import json
import math
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from benchmark import solve_nearest_neighbor, tour_length, two_opt as two_opt_pure  # noqa: E402


def two_opt_fast(coords, tour, max_passes=50):
    """Bit-exact numpy replica of benchmark.py two_opt (first-improvement, sweep restart).

    dist(a,b) = sqrt((ax-bx)**2 + (ay-by)**2); for IEEE doubles x**2 == x*x (single
    rounding), np.sqrt == math.sqrt on float64, and elementwise adds happen in the same
    order as the scalar code, so every comparison new_d < curr_d - 1e-6 matches the pure
    loop's decision exactly and the tour evolution is identical.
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


def main():
    ds = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "data", "tsp_dataset_1000.json")))
    base = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "benchmark_results_batch50.json")))
    base_by_id = {r["instance_id"]: r for r in base["instance_results"]}

    n_checked = 0
    n_len_match = 0
    fails = []

    # 1) All 50 NN tours: pure vs fast must be identical; length must equal baseline nn_opt_len
    print("== all 50 NN tours ==")
    t_pure_total = 0.0
    t_fast_total = 0.0
    for r in base["instance_results"]:
        iid = r["instance_id"]
        coords = ds[iid]["coordinates"]
        nn_tour = solve_nearest_neighbor(coords)
        t0 = time.perf_counter(); tp = two_opt_pure(coords, nn_tour); t_pure_total += time.perf_counter() - t0
        t0 = time.perf_counter(); tf = two_opt_fast(coords, nn_tour); t_fast_total += time.perf_counter() - t0
        lp, lf = tour_length(coords, tp), tour_length(coords, tf)
        ok_tour = (tp == tf)
        ok_len_base = (lf == base_by_id[iid]["nn_opt_len"])
        n_checked += 1
        if ok_tour and lf == lp:
            n_len_match += 1
        else:
            fails.append((iid, "nn", ok_tour, lp, lf))
        if not ok_len_base:
            fails.append((iid, "nn_vs_baseline", lf, base_by_id[iid]["nn_opt_len"]))
        print(f"#{iid} n={len(coords)} tour_equal={ok_tour} len={lf:.6f} baseline={base_by_id[iid]['nn_opt_len']:.6f} eq_base={lf == base_by_id[iid]['nn_opt_len']}")
    print(f"pure total {t_pure_total:.2f}s | fast total {t_fast_total:.2f}s | speedup {t_pure_total / max(t_fast_total, 1e-9):.1f}x")

    # 2) 6 saved Laya probe tours (small instances)
    print("== probe laya tours ==")
    probe = json.load(open(os.path.join(os.path.dirname(__file__), "..", "laya_upgrade", "probe_latest.json")))
    for iid, v in probe["instances"].items():
        iid = int(iid)
        coords = ds[iid]["coordinates"]
        tour = v["tour"]
        tp = two_opt_pure(coords, tour)
        tf = two_opt_fast(coords, tour)
        ok = (tp == tf) and tour_length(coords, tp) == tour_length(coords, tf) == v["opt2_len"]
        n_checked += 1
        n_len_match += ok
        if not ok:
            fails.append((iid, "laya_probe", tp == tf, tour_length(coords, tp), v["opt2_len"]))
        print(f"#{iid} n={len(coords)} equal={tp == tf} len_match={tour_length(coords, tf) == v['opt2_len']}")

    # 3) Stress: random tours (many improvements) on medium + one large instance
    print("== random-tour stress ==")
    rng = random.Random(123)
    for iid in (591, 166, 363):
        coords = ds[iid]["coordinates"]
        n = len(coords)
        for k in range(2):
            tour = list(range(n)); rng.shuffle(tour)
            t0 = time.perf_counter(); tp = two_opt_pure(coords, tour); tp_s = time.perf_counter() - t0
            t0 = time.perf_counter(); tf = two_opt_fast(coords, tour); tf_s = time.perf_counter() - t0
            ok = (tp == tf) and tour_length(coords, tp) == tour_length(coords, tf)
            n_checked += 1
            n_len_match += ok
            if not ok:
                fails.append((iid, f"rand{k}", tp == tf, tour_length(coords, tp), tour_length(coords, tf)))
            print(f"#{iid} rand{k}: n={n} equal={tp == tf} pure={tp_s:.2f}s fast={tf_s:.2f}s")

    print(f"\nCHECKS={n_checked} EXACT={n_len_match} FAILS={len(fails)}")
    if fails:
        for f in fails[:10]:
            print("FAIL:", f)
        sys.exit(1)
    print("ALL EXACT — two_opt_fast is bit-identical to the pure implementation")


if __name__ == "__main__":
    main()
