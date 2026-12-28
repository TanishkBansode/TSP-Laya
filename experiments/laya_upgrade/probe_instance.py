#!/usr/bin/env python3
"""Parity probe: run checkpoint_latest on given instances, record per-step
chosen slot + full probability vector + timings + agent precision/device.

Logic mirrors solve_tsp_laya.solve_with_laya exactly (same state/criteria
construction), plus recording. Usage:
  model/.venv/bin/python experiments/laya_upgrade/probe_instance.py \
      --instances 950,32,777,913,964,99 --out experiments/laya_upgrade/probe_0.4.13.json
Optional: --backend eager|auto|compile|... passed to Agent only if its
signature accepts it; otherwise recorded as unsupported.
"""
import argparse
import inspect
import json
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../..")
from solve_tsp_laya import tour_length, two_opt  # noqa: E402

K = 8
DATASET_PATH = "data/tsp_dataset_1000.json"
MODEL_PATH = "model/laya_tsp_model/checkpoint_latest"


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def solve_record(agent, coords):
    n = len(coords)
    visited = [0]
    unvisited = set(range(1, n))
    depot = coords[0]
    steps = []
    predict_times = []
    solve_t0 = time.perf_counter()
    for step in range(n - 1):
        curr = coords[visited[-1]]
        if len(unvisited) == 1:
            visited.append(unvisited.pop())
            break
        unvisited_list = list(unvisited)
        ctrd = (sum(coords[c][0] for c in unvisited_list) / len(unvisited_list),
                sum(coords[c][1] for c in unvisited_list) / len(unvisited_list))
        if step > 0:
            prev = coords[visited[-2]]
            vin = (curr[0] - prev[0], curr[1] - prev[1])
            vin_norm = math.hypot(*vin)
        else:
            prev = None
            vin, vin_norm = (0.0, 0.0), 0.0
        ranked = sorted(unvisited_list, key=lambda c: dist(curr, coords[c]))
        city_ranks = {c: r + 1 for r, c in enumerate(ranked)}
        cand_cities = ranked[:K]
        cand_dists = [dist(curr, coords[c]) for c in cand_cities]
        mean_d = max(sum(cand_dists) / len(cand_dists), 1e-6)
        criteria = {}
        for slot_idx in range(K):
            if slot_idx < len(cand_cities):
                cand = cand_cities[slot_idx]
                cc = coords[cand]
                step_d = dist(curr, cc)
                vout = (cc[0] - curr[0], cc[1] - curr[1])
                vout_norm = math.hypot(*vout)
                cos_val = (vin[0] * vout[0] + vin[1] * vout[1]) / (vin_norm * vout_norm) if vin_norm > 1e-7 and vout_norm > 1e-7 else 0.0
                cos_val = max(-1.0, min(1.0, cos_val))
                pool = [coords[o] for o in unvisited_list if o != cand]
                lookahead = min(dist(cc, p) for p in pool) if pool else 0.0
                criteria[f"slot_{slot_idx}"] = (
                    f"rank:{city_ranks[cand]} ndist:{step_d / mean_d:.2f} cos:{cos_val:.2f} dist:{step_d:.3f} "
                    f"ctr:{dist(cc, ctrd):.3f} lookahead:{lookahead:.3f} depot:{dist(cc, depot):.3f}")
            else:
                criteria[f"slot_{slot_idx}"] = "rank:99 ndist:99.00 cos:0.00 dist:99.000 ctr:99.000 lookahead:99.000 depot:99.000"
        coord_line = f"Current: ({curr[0]:.3f}, {curr[1]:.3f}) | " + (f"Prev: ({prev[0]:.3f}, {prev[1]:.3f}) | " if prev else "") + f"Depot: ({depot[0]:.3f}, {depot[1]:.3f})"
        pct = (len(visited) / n) * 100.0
        state = f"TSP Step {len(visited)}/{n} ({pct:.1f}% visited, {len(unvisited)} remaining)\n{coord_line}\nCluster Centroid: ({ctrd[0]:.3f}, {ctrd[1]:.3f})"
        questions = {"next_city": {"type": "choice",
                     "instructions": "Select the globally optimal candidate slot to extend the TSP tour:",
                     "criteria": criteria}}
        t0 = time.perf_counter()
        res = agent.predict(state, questions)
        predict_times.append(time.perf_counter() - t0)
        ans = res["answers"]["next_city"] if isinstance(res, dict) and "answers" in res else {}
        probs = ans.get("probabilities", {}) if isinstance(ans, dict) else {}
        valid_slots = [(s, p) for s, p in probs.items() if int(s.replace("slot_", "")) < len(cand_cities)]
        if valid_slots:
            best_slot, best_p = max(valid_slots, key=lambda x: x[1])
            picked = cand_cities[int(best_slot.replace("slot_", ""))]
        else:
            best_slot, best_p, picked = None, None, cand_cities[0]
        steps.append({
            "step": step, "curr_city": visited[-1], "cand_cities": cand_cities,
            "chosen_slot": best_slot, "chosen_city": picked,
            "probs": {k: float(v) for k, v in sorted(probs.items())},
            "answer_keys": sorted(ans.keys()) if isinstance(ans, dict) else str(type(ans)),
            "predict_ms": predict_times[-1] * 1000.0,
        })
        visited.append(picked)
        unvisited.remove(picked)
    solve_wall = time.perf_counter() - solve_t0
    return visited, steps, predict_times, solve_wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="950")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="extra steps trimmed from timing stats (warmup predict calls dropped per instance)")
    args = ap.parse_args()

    import laya
    from laya.agent import Agent

    report = {
        "laya_version": getattr(laya, "__version__", None),
        "model_path": args.model,
        "backend_arg": args.backend,
        "env": {k: v for k, v in os.environ.items() if k.startswith("LAYA_")},
        "agent_signature": str(inspect.signature(Agent.__init__)),
        "has_dtype_for": hasattr(Agent, "dtype_for"),
        "load_error": None, "instances": {},
    }
    kwargs = {}
    if args.backend is not None:
        if "backend" in inspect.signature(Agent.__init__).parameters:
            kwargs["backend"] = args.backend
        else:
            report["load_error"] = f"backend={args.backend} not in Agent signature"
            print(report["load_error"], file=sys.stderr)
            json.dump(report, open(args.out, "w"), indent=2)
            return 2
    t0 = time.perf_counter()
    agent = Agent(args.model, **kwargs)
    report["load_sec"] = time.perf_counter() - t0
    report["device"] = str(getattr(agent, "device", None))
    report["dtype"] = str(getattr(agent, "dtype", None))
    for bs in (1, 2, 8):
        try:
            report[f"dtype_for_{bs}"] = str(agent.dtype_for(bs))
        except Exception as e:
            report[f"dtype_for_{bs}"] = f"ERROR {type(e).__name__}: {e}"
    print(f"laya={report['laya_version']} device={report['device']} dtype={report['dtype']} "
          f"dtype_for(1)={report.get('dtype_for_1')} load={report['load_sec']:.2f}s", file=sys.stderr)

    with open(DATASET_PATH) as f:
        dataset = json.load(f)
    for inst_id in [int(x) for x in args.instances.split(",") if x.strip()]:
        inst = dataset[inst_id]
        coords, lkh_tour = inst["coordinates"], inst["tour"]
        lkh_len = tour_length(coords, lkh_tour)
        tour, steps, ptimes, wall = solve_record(agent, coords)
        raw_len = tour_length(coords, tour)
        _, opt_len = two_opt(coords, tour)
        trim = ptimes[args.warmup_steps:] if args.warmup_steps else ptimes
        rec = {
            "instance_id": inst_id, "nodes": len(coords), "lkh_len": lkh_len,
            "raw_len": raw_len, "raw_gap_pct": (raw_len - lkh_len) / lkh_len * 100,
            "opt2_len": opt_len, "opt2_gap_pct": (opt_len - lkh_len) / lkh_len * 100,
            "tour": tour,
            "solve_wall_sec": wall,
            "predict_ms_mean": statistics.mean(trim) * 1000 if trim else None,
            "predict_ms_median": statistics.median(trim) * 1000 if trim else None,
            "predict_ms_min": min(trim) * 1000 if trim else None,
            "predict_ms_max": max(trim) * 1000 if trim else None,
            "n_predict": len(ptimes),
            "steps": steps,
        }
        report["instances"][str(inst_id)] = rec
        print(f"#{inst_id} n={len(coords)} raw={raw_len:.4f} ({rec['raw_gap_pct']:+.2f}%) "
              f"+2opt={opt_len:.4f} ({rec['opt2_gap_pct']:+.2f}%) "
              f"predict median={rec['predict_ms_median']:.1f}ms mean={rec['predict_ms_mean']:.1f}ms wall={wall:.2f}s",
              file=sys.stderr)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
