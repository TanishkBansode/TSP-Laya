#!/usr/bin/env python3
"""VegaML (laya 0.7.0, Agent(vegaml=True)) evaluation for TSP slot-selection.

Cold zero-shot (fitted=False) then VegaAgent.fit on laya_train rows, on
instances 32 (27n), 777 (41n), 950 (70n). Uses ONLY the default 0.8B reader.
Never touches model/laya_tsp_model/. Results -> vegaml_results.json (this dir).
"""
import inspect
import json
import math
import os
import statistics
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = OUT_DIR / "vegaml_results.json"
DATASET_PATH = ROOT / "data" / "tsp_dataset_1000.json"
TRAIN_PATH = ROOT / "data" / "laya_train.jsonl"
VALID_PATH = ROOT / "data" / "laya_valid.jsonl"
K = 8
START = time.time()

results = {
    "laya_version": None, "vegaml_version": None,
    "inspect": {}, "load_sec": None, "cache_bytes_before": None,
    "cache_bytes_after": None, "device": None, "dtype": None,
    "agent_attrs": {}, "min_rows": None, "fitted_mode_attempted": None,
    "cold": {"instances": {}, "valid100_acc": None, "note": None},
    "fitted": {"fit_sec": None, "n_rows": None, "key_format_used": None,
               "fit_return_keys": None, "fit_report": None,
               "instances": {}, "valid100_acc": None,
               "ttt_valid100_acc": None, "note": None},
    "errors": [],
}


def save():
    RESULTS_PATH.write_text(json.dumps(results, indent=2, default=str))


def log(*a):
    print(f"[{time.time()-START:7.1f}s]", *a, flush=True)


def dir_bytes(p: Path):
    if not p.exists():
        return 0
    total = 0
    for f in p.rglob("*"):
        try:
            if f.is_file() and not f.is_symlink():
                total += f.stat().st_size
        except OSError:
            pass
    return total


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def tour_length(coords, tour):
    return sum(dist(coords[tour[i]], coords[tour[(i + 1) % len(tour)]]) for i in range(len(tour)))


def two_opt(coords, tour):
    best_tour = list(tour)
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                u1, v1 = best_tour[i], best_tour[i + 1]
                u2, v2 = best_tour[j], best_tour[(j + 1) % n]
                curr_d = dist(coords[u1], coords[v1]) + dist(coords[u2], coords[v2])
                new_d = dist(coords[u1], coords[u2]) + dist(coords[v1], coords[v2])
                if new_d < curr_d - 1e-6:
                    best_tour[i + 1:j + 1] = reversed(best_tour[i + 1:j + 1])
                    improved = True
                    break
            if improved:
                break
    return best_tour, tour_length(coords, best_tour)


def field_stats(steps):
    """Aggregate abstain/unbound/route/prediction_set over recorded steps."""
    pset_sizes = [s["prediction_set_size"] for s in steps if s["prediction_set_size"] is not None]
    routes = {}
    readouts = {}
    for s in steps:
        if s.get("route") is not None:
            routes[s["route"]] = routes.get(s["route"], 0) + 1
        if s.get("readout") is not None:
            readouts[str(s["readout"])] = readouts.get(str(s["readout"]), 0) + 1
    return {
        "n_steps": len(steps),
        "abstain_present": sum(1 for s in steps if s["abstain_present"]),
        "abstain_true": sum(1 for s in steps if s["abstain"] is True),
        "abstain_values": sorted({str(s["abstain"]) for s in steps}),
        "unbound_present": sum(1 for s in steps if s["unbound_present"]),
        "unbound_true": sum(1 for s in steps if s["unbound"] is True),
        "unbound_values": sorted({str(s["unbound"]) for s in steps}),
        "route_counts": routes,
        "readout_counts": readouts,
        "prediction_set_present": sum(1 for s in steps if s["prediction_set_present"]),
        "prediction_set_size_mean": (sum(pset_sizes) / len(pset_sizes)) if pset_sizes else None,
        "prediction_set_size_min": min(pset_sizes) if pset_sizes else None,
        "prediction_set_size_max": max(pset_sizes) if pset_sizes else None,
        "prediction_set_size_dist": {str(v): pset_sizes.count(v) for v in sorted(set(pset_sizes))},
    }


def solve_tour(agent, coords, mode=None):
    """Copy of solve_with_laya from solve_tsp_laya.py, instrumented."""
    n = len(coords)
    visited = [0]
    unvisited = set(range(1, n))
    depot = coords[0]
    steps = []
    times = []

    for step in range(n - 1):
        curr = coords[visited[-1]]
        if len(unvisited) == 1:
            visited.append(unvisited.pop())
            break
        unvisited_list = list(unvisited)
        ctrd = (
            sum(coords[c][0] for c in unvisited_list) / len(unvisited_list),
            sum(coords[c][1] for c in unvisited_list) / len(unvisited_list),
        )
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
                    f"ctr:{dist(cc, ctrd):.3f} lookahead:{lookahead:.3f} depot:{dist(cc, depot):.3f}"
                )
            else:
                criteria[f"slot_{slot_idx}"] = "rank:99 ndist:99.00 cos:0.00 dist:99.000 ctr:99.000 lookahead:99.000 depot:99.000"
        coord_line = f"Current: ({curr[0]:.3f}, {curr[1]:.3f}) | " + (f"Prev: ({prev[0]:.3f}, {prev[1]:.3f}) | " if prev else "") + f"Depot: ({depot[0]:.3f}, {depot[1]:.3f})"
        pct = (len(visited) / n) * 100.0
        state = f"TSP Step {len(visited)}/{n} ({pct:.1f}% visited, {len(unvisited)} remaining)\n{coord_line}\nCluster Centroid: ({ctrd[0]:.3f}, {ctrd[1]:.3f})"
        questions = {
            "next_city": {
                "type": "choice",
                "instructions": "Select the globally optimal candidate slot to extend the TSP tour:",
                "criteria": criteria,
            }
        }
        t0 = time.perf_counter()
        kw = {"mode": mode} if mode else {}
        res = agent.predict(state, questions, **kw)
        ms = (time.perf_counter() - t0) * 1000.0
        times.append(ms)
        ans = res["answers"]["next_city"]
        probs = ans.get("probabilities", {}) or {}
        valid_slots = [(slot, p) for slot, p in probs.items()
                       if str(slot).startswith("slot_") and int(str(slot).replace("slot_", "")) < len(cand_cities)]
        chosen_slot = max(valid_slots, key=lambda x: x[1])[0] if valid_slots else "slot_0"
        chosen_city = cand_cities[int(str(chosen_slot).replace("slot_", ""))]
        pset = ans.get("prediction_set")
        steps.append({
            "step": step, "curr_city": visited[-1], "cand_cities": cand_cities,
            "chosen_slot": chosen_slot, "chosen_city": chosen_city,
            "probs": {str(k): float(v) for k, v in probs.items()},
            "abstain_present": "abstain" in ans and ans.get("abstain") is not None,
            "abstain": ans.get("abstain"),
            "unbound_present": "unbound" in ans and ans.get("unbound") is not None,
            "unbound": ans.get("unbound"),
            "route": ans.get("route"),
            "readout": ans.get("readout"),
            "prediction_set_present": pset is not None,
            "prediction_set": [str(x) for x in pset] if pset is not None else None,
            "prediction_set_size": len(pset) if pset is not None else None,
            "answer_keys": sorted(ans.keys()),
            "predict_ms": ms,
        })
        visited.append(chosen_city)
        unvisited.remove(chosen_city)
        if (step + 1) % 10 == 0 or step == 0:
            log(f"  step {step+1}/{n-1} ms={ms:.0f} chosen={chosen_slot} route={ans.get('route')} readout={ans.get('readout')}")
    return visited, steps, times


def run_instance(agent, inst_id, dataset, mode=None):
    inst = dataset[inst_id]
    coords = inst["coordinates"]
    lkh_len = tour_length(coords, inst["tour"])
    t0 = time.time()
    tour, steps, times = solve_tour(agent, coords, mode=mode)
    wall = time.time() - t0
    raw_len = tour_length(coords, tour)
    _, opt2_len = two_opt(coords, tour)
    out = {
        "instance_id": inst_id, "nodes": len(coords), "mode": mode,
        "lkh_len": lkh_len, "raw_len": raw_len,
        "raw_gap_pct": (raw_len - lkh_len) / lkh_len * 100,
        "opt2_len": opt2_len, "opt2_gap_pct": (opt2_len - lkh_len) / lkh_len * 100,
        "tour": tour, "solve_wall_sec": wall, "n_predict": len(times),
        "predict_ms_median": statistics.median(times) if times else None,
        "predict_ms_mean": (sum(times) / len(times)) if times else None,
        "predict_ms_min": min(times) if times else None,
        "predict_ms_max": max(times) if times else None,
        "field_stats": field_stats(steps),
        "steps": steps,
    }
    log(f"instance {inst_id}: raw {raw_len:.4f} gap {out['raw_gap_pct']:+.2f}% "
        f"2opt {opt2_len:.4f} gap {out['opt2_gap_pct']:+.2f}% "
        f"median_ms {out['predict_ms_median']:.0f}" if times else f"instance {inst_id} done")
    return out


def valid_accuracy(agent, rows, mode=None, n=100):
    hits = 0
    times = []
    readouts = {}
    for i, row in enumerate(rows[:n]):
        t0 = time.perf_counter()
        kw = {"mode": mode} if mode else {}
        res = agent.predict(row["state"], row["questions"], **kw)
        times.append((time.perf_counter() - t0) * 1000.0)
        ans = res["answers"]["next_city"]
        probs = ans.get("probabilities", {}) or {}
        pred = max(probs, key=probs.get) if probs else None
        gold = row["expected"]["next_city"] if "expected" in row else row["gold"]["next_city"]
        hits += int(str(pred) == str(gold))
        ro = str(ans.get("readout"))
        readouts[ro] = readouts.get(ro, 0) + 1
        if (i + 1) % 25 == 0:
            log(f"  valid {i+1}/{n} acc_so_far={hits/(i+1):.3f}")
    return {"n": min(n, len(rows)), "hits": hits,
            "accuracy": hits / min(n, len(rows)),
            "predict_ms_median": statistics.median(times) if times else None,
            "readout_counts": readouts}


def main():
    for pkg, key in (("laya", "laya_version"), ("vegaml", "vegaml_version")):
        try:
            results[key] = metadata.version(pkg)
        except Exception as e:
            results[key] = f"unknown ({e})"
    log(f"laya={results['laya_version']} vegaml={results['vegaml_version']}")

    from laya.agent import Agent
    from laya.vega import VegaAgent

    example_q = {"next_city": {
        "type": "choice",
        "instructions": "Select the globally optimal candidate slot to extend the TSP tour:",
        "criteria": {f"slot_{i}": f"rank:{i+1} ndist:1.00 cos:0.00 dist:0.100 ctr:0.100 lookahead:0.010 depot:0.100" for i in range(8)},
    }}
    try:
        results["min_rows"] = VegaAgent.min_rows(example_q)
    except Exception as e:
        results["errors"].append(f"min_rows failed: {e!r}")
        results["min_rows"] = None
    results["inspect"] = {
        "Agent.__init__": str(inspect.signature(Agent.__init__)),
        "VegaAgent.__init__": str(inspect.signature(VegaAgent.__init__)),
        "VegaAgent.fit": str(inspect.signature(VegaAgent.fit)),
        "VegaAgent.min_rows": str(inspect.signature(VegaAgent.min_rows)),
        "Agent_vegaml_param": "vegaml: bool | str | None = None (Agent.__init__); passes through to VegaAgent(vegaml=...)",
        "VegaAgent_fitted_param": "fitted: bool = True (VegaAgent.__init__) -> fitted=False supported for zero-shot",
    }
    log("Agent sig:", results["inspect"]["Agent.__init__"][:200])
    log("VegaAgent.fit sig:", results["inspect"]["VegaAgent.fit"])
    log("min_rows(8-slot choice) =", results["min_rows"])
    save()

    hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--nandakishorm--vega-U"
    results["cache_bytes_before"] = dir_bytes(hf_cache)
    log(f"vega-U cache bytes before: {results['cache_bytes_before']}")

    agent = None
    load_err = None
    t0 = time.time()
    try:
        agent = Agent(vegaml=True, fitted=False)
        results["fitted_mode_attempted"] = "Agent(vegaml=True, fitted=False) -> VegaAgent(fitted=False)"
    except Exception as e:
        load_err = e
        results["errors"].append(f"primary load Agent(vegaml=True, fitted=False) failed: {e!r}")
        log("primary load failed, trying fallback laya.load(vegaml=True):", repr(e))
        traceback.print_exc()
        try:
            import laya
            agent = laya.load(vegaml=True)
            try:
                agent.fitted = False
            except Exception:
                pass
            results["fitted_mode_attempted"] = "fallback laya.load(vegaml=True) + agent.fitted=False"
        except Exception as e2:
            results["errors"].append(f"fallback load laya.load(vegaml=True) failed: {e2!r}")
            log("fallback load also failed:", repr(e2))
            traceback.print_exc()
    results["load_sec"] = time.time() - t0
    results["cache_bytes_after"] = dir_bytes(hf_cache)
    log(f"load_sec={results['load_sec']:.1f} cache_after={results['cache_bytes_after']} "
        f"downloaded~{results['cache_bytes_after']-results['cache_bytes_before']}")
    if agent is None:
        save()
        log("LOAD FAILED - stopping")
        return
    log("agent type:", type(agent).__name__, "repr:", repr(agent)[:200])

    # device / dtype attributes if present
    attrs = {}
    for name in ("device", "model_id", "model_id_or_path", "max_len", "alpha", "risk", "target_precision", "folds", "fitted"):
        try:
            v = getattr(agent, name, None)
            attrs[name] = str(v) if v is not None else None
        except Exception as e:
            attrs[name] = f"<err {e!r}>"
    try:
        attrs["vega_engine_device"] = str(getattr(agent.vega.engine, "device", None))
    except Exception:
        pass
    try:
        cfg = getattr(agent.vega.engine, "cfg", None)
        attrs["engine_cfg_keys"] = sorted(cfg.keys()) if isinstance(cfg, dict) else str(type(cfg))
        if isinstance(cfg, dict):
            attrs["engine_cfg_max_len"] = cfg.get("max_len")
    except Exception:
        pass
    dtype = None
    try:
        import torch
        model = None
        eng = agent.vega.engine
        for cand in (getattr(eng, "perc", None), getattr(eng, "model", None), eng):
            m = getattr(cand, "model", cand) if cand is not None else None
            if m is not None and hasattr(m, "parameters"):
                model = m
                break
            if cand is not None and hasattr(cand, "parameters"):
                try:
                    p = next(cand.parameters())
                    dtype = str(p.dtype)
                    break
                except Exception:
                    continue
        if dtype is None and model is not None:
            dtype = str(next(model.parameters()).dtype)
        attrs["torch_device_type"] = str(torch.get_default_device()) if hasattr(torch, "get_default_device") else "n/a"
    except Exception as e:
        attrs["dtype_probe_error"] = repr(e)
    results["device"] = attrs.get("device") or attrs.get("vega_engine_device")
    results["dtype"] = dtype
    results["agent_attrs"] = attrs
    log("attrs:", attrs, "dtype:", dtype)
    save()

    with open(DATASET_PATH) as f:
        dataset = json.load(f)

    # ---- COLD zero-shot: instance 32 first ----
    median32 = None
    try:
        cold32 = run_instance(agent, 32, dataset)
        results["cold"]["instances"]["32"] = cold32
        median32 = cold32["predict_ms_median"]
        save()
    except Exception as e:
        results["errors"].append(f"cold instance 32 failed: {e!r}")
        log("cold 32 failed:", repr(e))
        traceback.print_exc()
        save()
        return

    fast_enough = median32 is not None and median32 <= 3000
    if fast_enough:
        for iid in (777, 950):
            try:
                results["cold"]["instances"][str(iid)] = run_instance(agent, iid, dataset)
                save()
            except Exception as e:
                results["errors"].append(f"cold instance {iid} failed: {e!r}")
                log(f"cold {iid} failed:", repr(e))
                traceback.print_exc()
                save()
    else:
        results["cold"]["note"] = (f"cold32 median {median32:.0f}ms > 3000ms: skipped larger cold instances (777, 950) per protocol")
        log(results["cold"]["note"])
        save()

    # ---- COLD valid100 (before fit) ----
    try:
        with open(VALID_PATH) as f:
            valid_rows = [json.loads(line) for line in f if line.strip()]
        log("cold valid100...")
        results["cold"]["valid100_acc"] = valid_accuracy(agent, valid_rows, n=100)
        log("cold valid100:", results["cold"]["valid100_acc"])
        save()
    except Exception as e:
        results["errors"].append(f"cold valid100 failed: {e!r}")
        log("cold valid100 failed:", repr(e))
        traceback.print_exc()
        save()

    # ---- FIT ----
    min_rows = results["min_rows"] or 54
    n_fit_req = 500 if min_rows <= 500 else min(min_rows, 2000)
    try:
        with open(TRAIN_PATH) as f:
            train_rows_all = [json.loads(line) for line in f if line.strip()]
        fit_rows = train_rows_all[:n_fit_req]
        results["fitted"]["n_rows"] = len(fit_rows)
        log(f"fitting on first {len(fit_rows)} train rows (native 'expected' key try)...")
        t0 = time.time()
        try:
            fit_rep = agent.fit(fit_rows)
            results["fitted"]["key_format_used"] = "expected (native; VegaAgent._examples accepts gold or expected)"
        except Exception as e1:
            results["errors"].append(f"fit with native 'expected' failed, retrying with 'gold': {e1!r}")
            log("native expected fit failed, retrying converted to gold:", repr(e1))
            conv = [{"state": r["state"], "questions": r["questions"], "gold": r["expected"]} for r in fit_rows]
            fit_rep = agent.fit(conv)
            results["fitted"]["key_format_used"] = "gold (converted from expected after native attempt failed)"
        results["fitted"]["fit_sec"] = time.time() - t0
        results["fitted"]["fit_return_keys"] = sorted(fit_rep.keys()) if isinstance(fit_rep, dict) else str(type(fit_rep))
        results["fitted"]["fit_report"] = fit_rep
        log(f"fit done sec={results['fitted']['fit_sec']:.1f} keys={results['fitted']['fit_return_keys']}")
        log("fit_report heads/serving/kept:", json.dumps(
            {k: fit_rep.get(k) for k in ("serving", "kept", "n_rows", "n_fit", "n_calibrate")}, default=str))
        if isinstance(fit_rep, dict) and "heads" in fit_rep:
            log("heads report:", json.dumps(fit_rep["heads"], default=str)[:2000])
        save()
    except Exception as e:
        results["errors"].append(f"fit failed: {e!r}")
        log("fit failed:", repr(e))
        traceback.print_exc()
        save()
        return

    # ---- FITTED tours ----
    try:
        results["fitted"]["instances"]["32"] = run_instance(agent, 32, dataset)
        save()
        if fast_enough:
            results["fitted"]["instances"]["950"] = run_instance(agent, 950, dataset)
            save()
        else:
            results["fitted"]["note"] = "cold median >3s/step: fitted 950 skipped per protocol (only 32)"
            save()
    except Exception as e:
        results["errors"].append(f"fitted tour failed: {e!r}")
        log("fitted tour failed:", repr(e))
        traceback.print_exc()
        save()

    # ---- FITTED valid100 ----
    try:
        log("fitted valid100 (auto)...")
        results["fitted"]["valid100_acc"] = valid_accuracy(agent, valid_rows, n=100)
        log("fitted valid100:", results["fitted"]["valid100_acc"])
        save()
    except Exception as e:
        results["errors"].append(f"fitted valid100 failed: {e!r}")
        log("fitted valid100 failed:", repr(e))
        traceback.print_exc()
        save()

    # If head fitted but auto gate did not serve it, measure forced ttt head (time permitting)
    try:
        heads = (results["fitted"]["fit_report"] or {}).get("heads", {})
        nc = heads.get("next_city", {}) if isinstance(heads, dict) else {}
        used = nc.get("used_by_auto") if isinstance(nc, dict) else None
        fitted_ok = nc.get("fitted") if isinstance(nc, dict) else None
        readout_auto = (results["fitted"]["valid100_acc"] or {}).get("readout_counts", {})
        served = any(k not in ("engine", "None") for k in readout_auto)
        elapsed = time.time() - START
        log(f"head fitted={fitted_ok} used_by_auto={used} auto_readouts={readout_auto} elapsed={elapsed:.0f}s")
        if fitted_ok and not served and elapsed < 1500:
            log("head not served by auto; forced mode='ttt' valid100...")
            results["fitted"]["ttt_valid100_acc"] = valid_accuracy(agent, valid_rows, mode="ttt", n=100)
            log("ttt valid100:", results["fitted"]["ttt_valid100_acc"])
            save()
    except Exception as e:
        results["errors"].append(f"ttt valid100 failed/skipped: {e!r}")
        log("ttt valid100 issue:", repr(e))
        save()

    save()
    log("DONE. results ->", RESULTS_PATH)


if __name__ == "__main__":
    main()
