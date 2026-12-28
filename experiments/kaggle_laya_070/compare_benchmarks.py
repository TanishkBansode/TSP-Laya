#!/usr/bin/env python3
"""
Compare Laya 0.4.13 MPS baseline (benchmark_results_batch50.json) against
Laya 0.7.0 CUDA Kaggle outputs in experiments/kaggle_laya_070/output/.

Writes:
  experiments/kaggle_laya_070/BENCHMARK_COMPARISON.md
  experiments/kaggle_laya_070/laya_0413_vs_070_comparison.png

Robust to missing/partial Kaggle JSONs (reports them as missing with reason
taken from the JSON `error` field when present).
"""
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
BASELINE_PATH = os.path.join(REPO_ROOT, "benchmark_results_batch50.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
REPORT_PATH = os.path.join(SCRIPT_DIR, "BENCHMARK_COMPARISON.md")
CHART_PATH = os.path.join(SCRIPT_DIR, "laya_0413_vs_070_comparison.png")

METHODS = [
    # key, display label, filename (None = local baseline)
    ("baseline_0413_mps", "Laya 0.4.13 Fine-Tuned (MPS baseline)", None),
    ("070_eager", "Laya 0.7.0 Fine-Tuned (CUDA eager)", "bench50_laya070_classic_eager.json"),
    ("070_compile", "Laya 0.7.0 Fine-Tuned (CUDA compile)", "bench_laya070_classic_compile.json"),
    ("070_base", "Laya 0.7.0 Base Zero-Shot (CUDA)", "bench50_laya070_base_zeroshot.json"),
    ("070_vegaml", "Laya 0.7.0 VegaML 0.8B Fitted (CUDA)", "bench50_laya070_vegaml_fitted.json"),
]

BUCKETS = [
    ("Small (20-50)", lambda n: 20 <= n <= 50),
    ("Medium (51-100)", lambda n: 50 < n <= 100),
    ("Large (101-300)", lambda n: 100 < n <= 300),
    ("X-Large (301-500)", lambda n: n > 300),
]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def agg_from_results(results):
    """Aggregate exactly like benchmark.py does."""
    n = len(results)
    if n == 0:
        return None
    def mean(key):
        vals = [r[key] for r in results if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None
    raw_wins = sum(1 for r in results if r.get("raw_win"))
    opt_wins = sum(1 for r in results if r.get("opt_win"))
    return {
        "n": n,
        "mean_lkh": mean("lkh_len"),
        "mean_raw_len": mean("laya_len"),
        "mean_raw_gap": mean("laya_gap"),
        "mean_opt_len": mean("laya_opt_len"),
        "mean_opt_gap": mean("laya_opt_gap"),
        "raw_win_rate": raw_wins / n * 100.0,
        "opt_win_rate": opt_wins / n * 100.0,
        "total_raw_wins": raw_wins,
        "total_opt_wins": opt_wins,
        "predict_ms_median": _predict_median(results),
        "laya_time_total": sum(r.get("laya_time") or 0 for r in results),
        "n_predict_total": sum(r.get("n_predict") or (r["nodes"] - 2) for r in results),
    }


def _predict_median(results):
    # preferred: file-level aggregate saved by kernel script
    for r in results:
        if r.get("predict_ms_median") is not None:
            # per-instance median-of-medians approximation if ms lists absent
            pass
    meds = [r["predict_ms_median"] for r in results if r.get("predict_ms_median") is not None]
    if meds:
        meds_sorted = sorted(meds)
        m = len(meds_sorted)
        return meds_sorted[m // 2] if m % 2 else 0.5 * (meds_sorted[m // 2 - 1] + meds_sorted[m // 2])
    return None


def bucket_stats(results):
    out = {}
    for label, pred in BUCKETS:
        sub = [r for r in results if pred(r["nodes"])]
        if not sub:
            out[label] = None
            continue
        m = len(sub)
        out[label] = {
            "count": m,
            "mean_lkh": sum(r["lkh_len"] for r in sub) / m,
            "mean_raw_len": sum(r["laya_len"] for r in sub) / m,
            "mean_raw_gap": sum(r["laya_gap"] for r in sub) / m,
            "mean_opt_len": sum(r["laya_opt_len"] for r in sub) / m,
            "mean_opt_gap": sum(r["laya_opt_gap"] for r in sub) / m,
            "raw_win_rate": sum(1 for r in sub if r.get("raw_win")) / m * 100.0,
            "opt_win_rate": sum(1 for r in sub if r.get("opt_win")) / m * 100.0,
        }
    return out


def nn_aggregate(results):
    n = len(results)
    if not n:
        return None
    return {
        "n": n,
        "mean_lkh": sum(r["lkh_len"] for r in results) / n,
        "mean_raw_len": sum(r["nn_len"] for r in results) / n,
        "mean_raw_gap": sum(r["nn_gap"] for r in results) / n,
        "mean_opt_len": sum(r["nn_opt_len"] for r in results) / n,
        "mean_opt_gap": sum(r["nn_opt_gap"] for r in results) / n,
        "nn_time_total": sum(r.get("nn_time") or 0 for r in results),
    }


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def fmt_pct(x, nd=2):
    return "n/a" if x is None else f"{x:+.{nd}f}%"


def main():
    baseline = load_json(BASELINE_PATH)
    base_results = baseline["instance_results"]

    methods = {}   # key -> {"label", "data"(json or None), "results", "agg", "buckets", "note"}
    for key, label, fname in METHODS:
        entry = {"label": label, "data": None, "results": [], "agg": None, "buckets": {}, "note": ""}
        if fname is None:
            entry["data"] = baseline
            entry["results"] = base_results
            entry["buckets"] = bucket_stats(base_results)
            a = agg_from_results(base_results)
            # baseline JSON has no per-step predict ms; total runtime from file
            a["total_time_sec"] = baseline.get("total_time_sec")
            a["predict_ms_median"] = None
            entry["agg"] = a
            entry["note"] = "Local MPS run (0.4.13). Per-step ms not recorded in baseline JSON (~102ms measured in upgrade probe)."
        else:
            path = os.path.join(OUTPUT_DIR, fname)
            if not os.path.exists(path):
                entry["note"] = f"missing file: output/{fname}"
            else:
                try:
                    data = load_json(path)
                except Exception as e:
                    entry["note"] = f"unreadable {fname}: {type(e).__name__}: {e}"
                    data = None
                if data is not None:
                    entry["data"] = data
                    entry["results"] = data.get("instance_results") or []
                    entry["buckets"] = bucket_stats(entry["results"])
                    a = agg_from_results(entry["results"])
                    if a is not None:
                        a["total_time_sec"] = data.get("total_time_sec")
                        if data.get("predict_ms_median_all") is not None:
                            a["predict_ms_median"] = data["predict_ms_median_all"]
                    entry["agg"] = a
                    bits = []
                    if data.get("error"):
                        bits.append("KERNEL ERROR: " + str(data["error"])[:300].replace("\n", " "))
                    if not data.get("complete", True):
                        bits.append(f"incomplete (n={len(entry['results'])})")
                    if data.get("laya_version"):
                        bits.append(f"laya={data['laya_version']}")
                    if data.get("device"):
                        bits.append(f"device={data['device']}")
                    if data.get("extra"):
                        bits.append("extra: " + json.dumps(data["extra"])[:500])
                    entry["note"] = "; ".join(bits)
        methods[key] = entry

    nn_agg = nn_aggregate(base_results)

    # ---- exact parity: baseline vs 070 eager (and vs compile if full 50) ----
    def parity(other_key):
        other = {r["instance_id"]: r for r in methods[other_key]["results"]}
        rows = []
        for r in base_results:
            o = other.get(r["instance_id"])
            if o is None:
                continue
            rows.append({
                "instance_id": r["instance_id"], "nodes": r["nodes"],
                "base_raw": r["laya_len"], "new_raw": o["laya_len"],
                "d_raw": o["laya_len"] - r["laya_len"],
                "base_opt": r["laya_opt_len"], "new_opt": o["laya_opt_len"],
                "d_opt": o["laya_opt_len"] - r["laya_opt_len"],
            })
        return rows

    parity_eager = parity("070_eager")
    parity_compile = parity("070_compile")

    # ---- markdown report ----
    lines = []
    lines.append("# TSP Benchmark Comparison — Laya 0.4.13 (MPS) vs Laya 0.7.0 (Kaggle CUDA)\n")
    lines.append(f"Baseline: `benchmark_results_batch50.json` (n={baseline.get('total_instances')}, "
                 f"total_time={baseline.get('total_time_sec')}s). Same 50 stratified held-out instances "
                 f"(SEED=42, VALID_FRAC=0.1) and metric formulas for all rows.\n")

    # environment stamps
    lines.append("## Environment stamps (from Kaggle JSONs)\n")
    for key, label, _ in METHODS[1:]:
        d = methods[key]["data"]
        if d:
            mach = d.get("machine") or {}
            gpus = ", ".join(f"{g.get('name')} {g.get('total_vram_gb')}GB" for g in mach.get("gpus", []))
            lines.append(f"- **{label}**: laya={d.get('laya_version')} vegaml={mach.get('vegaml_version')} "
                         f"torch={mach.get('torch_version')} device={d.get('device')} dtype={d.get('dtype')} "
                         f"dtype_for(1)={d.get('dtype_for_1')} backend={d.get('backend')} load_sec={fmt(d.get('load_sec'))} "
                         f"GPUs=[{gpus}] complete={d.get('complete')} instances_computed={len(methods[key]['results'])}")
            if d.get("error"):
                lines.append(f"  - error: `{str(d['error'])[:600]}`")
        else:
            lines.append(f"- **{label}**: NOT AVAILABLE — {methods[key]['note']}")
    lines.append("")

    # aggregate table
    lines.append("## Aggregate (all instances computed)\n")
    lines.append("| Method | n | Mean LKH | Raw Len | Raw Gap % | +2-Opt Len | +2-Opt Gap % | Win Raw vs NN | Win +2Opt vs NN | Total Runtime (s) | Median ms/decision |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, label, _ in METHODS:
        a = methods[key]["agg"]
        if a is None:
            lines.append(f"| {label} | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| {label} | {a['n']} | {fmt(a['mean_lkh'])} | {fmt(a['mean_raw_len'])} | {fmt_pct(a['mean_raw_gap'])} "
            f"| {fmt(a['mean_opt_len'])} | {fmt_pct(a['mean_opt_gap'])} "
            f"| {a['total_raw_wins']}/{a['n']} ({fmt(a['raw_win_rate'],1)}%) "
            f"| {a['total_opt_wins']}/{a['n']} ({fmt(a['opt_win_rate'],1)}%) "
            f"| {fmt(a.get('total_time_sec'),1)} | {fmt(a.get('predict_ms_median'),1)} |"
        )
    if nn_agg:
        lines.append(
            f"| Nearest Neighbor | {nn_agg['n']} | {fmt(nn_agg['mean_lkh'])} | {fmt(nn_agg['mean_raw_len'])} "
            f"| {fmt_pct(nn_agg['mean_raw_gap'])} | {fmt(nn_agg['mean_opt_len'])} | {fmt_pct(nn_agg['mean_opt_gap'])} "
            f"| — | — | {fmt(nn_agg['nn_time_total'],1)} (NN only, from baseline) | n/a |"
        )
    lines.append("")
    lines.append("Notes per method:")
    for key, label, _ in METHODS:
        if methods[key]["note"]:
            lines.append(f"- **{label}**: {methods[key]['note']}")
    lines.append("")

    # bucket breakdown
    lines.append("## Per-scale bucket breakdown (Raw Gap % / +2-Opt Gap %, wins)\n")
    for blabel, _ in BUCKETS:
        lines.append(f"### {blabel}\n")
        lines.append("| Method | n | Mean LKH | Raw Len | Raw Gap % | +2-Opt Len | +2-Opt Gap % | Raw Win % | +2Opt Win % |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for key, label, _ in METHODS:
            b = methods[key]["buckets"].get(blabel)
            if b is None:
                lines.append(f"| {label} | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            else:
                lines.append(
                    f"| {label} | {b['count']} | {fmt(b['mean_lkh'])} | {fmt(b['mean_raw_len'])} | {fmt_pct(b['mean_raw_gap'])} "
                    f"| {fmt(b['mean_opt_len'])} | {fmt_pct(b['mean_opt_gap'])} | {fmt(b['raw_win_rate'],1)} | {fmt(b['opt_win_rate'],1)} |"
                )
        # NN bucket row from baseline
        sub = [r for r in base_results if dict(BUCKETS)[blabel](r["nodes"])] if False else None
        nnb = bucket_stats(base_results).get(blabel)
        if nnb:
            # bucket_stats computes laya fields; NN means recomputed here from nn_* keys
            pred = dict(BUCKETS)[blabel]
            s2 = [r for r in base_results if pred(r["nodes"])]
            m = len(s2)
            lines.append(
                f"| Nearest Neighbor | {m} | {fmt(sum(r['lkh_len'] for r in s2)/m)} | {fmt(sum(r['nn_len'] for r in s2)/m)} "
                f"| {fmt_pct(sum(r['nn_gap'] for r in s2)/m)} | {fmt(sum(r['nn_opt_len'] for r in s2)/m)} "
                f"| {fmt_pct(sum(r['nn_opt_gap'] for r in s2)/m)} | — | — |"
            )
        lines.append("")

    # parity
    def parity_section(title, rows):
        lines.append(f"## Exact parity: 0.4.13 MPS vs {title}\n")
        if not rows:
            lines.append("_No overlapping instances available._\n")
            return
        n_raw_diff = sum(1 for r in rows if abs(r["d_raw"]) > 1e-6)
        n_opt_diff = sum(1 for r in rows if abs(r["d_opt"]) > 1e-6)
        max_raw = max(abs(r["d_raw"]) for r in rows)
        max_opt = max(abs(r["d_opt"]) for r in rows)
        lines.append(f"- Instances compared: {len(rows)}")
        lines.append(f"- Raw tour-length deltas > 1e-6: **{n_raw_diff}** (max |Δ| = {max_raw:.3e})")
        lines.append(f"- +2-Opt tour-length deltas > 1e-6: **{n_opt_diff}** (max |Δ| = {max_opt:.3e})")
        diffs = [r for r in rows if abs(r["d_raw"]) > 1e-6 or abs(r["d_opt"]) > 1e-6]
        if diffs:
            lines.append("")
            lines.append("| Instance | Nodes | Base Raw | New Raw | Δ Raw | Base +2Opt | New +2Opt | Δ +2Opt |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for r in diffs:
                lines.append(f"| #{r['instance_id']} | {r['nodes']} | {r['base_raw']:.6f} | {r['new_raw']:.6f} "
                             f"| {r['d_raw']:+.2e} | {r['base_opt']:.6f} | {r['new_opt']:.6f} | {r['d_opt']:+.2e} |")
        lines.append("")

    parity_section("Laya 0.7.0 CUDA eager", parity_eager)
    parity_section("Laya 0.7.0 CUDA compile", parity_compile)

    # vegaml fields summary if present
    vg = methods["070_vegaml"]["data"]
    if vg and vg.get("extra"):
        lines.append("## VegaML extra info (from kernel JSON)\n")
        lines.append("```json")
        lines.append(json.dumps(vg["extra"], indent=2)[:4000])
        lines.append("```\n")

    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {REPORT_PATH}")

    # ---- chart ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        chart_methods = []
        for key, label, _ in METHODS:
            if methods[key]["agg"] is not None:
                chart_methods.append((label, methods[key]["agg"], methods[key]["results"]))
        if nn_agg:
            chart_methods.append(("Nearest Neighbor", {
                "mean_raw_gap": nn_agg["mean_raw_gap"], "mean_opt_gap": nn_agg["mean_opt_gap"]}, base_results))

        fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor="#0d1117")
        for ax, field, title in [
            (axes[0], "mean_raw_gap", "Raw optimality gap vs LKH (%) — lower is better"),
            (axes[1], "mean_opt_gap", "+2-Opt optimality gap vs LKH (%) — lower is better"),
        ]:
            ax.set_facecolor("#0d1117")
            labels = [lbl.replace(" (MPS baseline)", "").replace(" Fine-Tuned", "").replace("Laya ", "L ")
                      for lbl, _, _ in chart_methods]
            vals = [a.get(field) or 0 for _, a, _ in chart_methods]
            bars = ax.bar(range(len(vals)), vals, color=["#f87171", "#34d399", "#38bdf8", "#fbbf24", "#a78bfa", "#94a3b8"][:len(vals)],
                          edgecolor="white", linewidth=0.5)
            ax.set_title(title, color="white", fontsize=11)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels(labels, rotation=28, ha="right", color="white", fontsize=9)
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color("#30363d")
            ax.grid(axis="y", color="#30363d", linewidth=0.5)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.01 + 0.2,
                        f"{v:.1f}%", ha="center", color="white", fontsize=9)
            if vals:
                ax.set_ylim(0, max(vals) * 1.18)
        fig.suptitle("TSP gaps: Laya 0.4.13 (MPS baseline) vs Laya 0.7.0 (Kaggle CUDA T4) — 50 held-out instances",
                     color="white", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(CHART_PATH, dpi=160, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"wrote {CHART_PATH}")
    except Exception as e:
        print(f"chart failed: {type(e).__name__}: {e}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
