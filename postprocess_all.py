#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, os, json, re, csv
from pathlib import Path
from typing import Dict, Any, List, Optional

def load_json(p: Path):
    with open(p, 'r') as f:
        return json.load(f)

def avg_throughput(jsonl_path: Path):
    thpts = []
    if not jsonl_path.exists():
        return None
    with open(jsonl_path, 'r') as f:
        for line in f:
            try:
                r = json.loads(line)
                if 'throughput' in r:
                    thpts.append(float(r['throughput']))
            except Exception:
                pass
    return sum(thpts)/len(thpts) if thpts else None

def parse_meta_from_name(run_name: str):
    meta = {}
    m = re.search(r"b(\d+)-(\d+)", run_name)
    if m:
        meta['pp_balance'] = f"{m.group(1)},{m.group(2)}"
    m = re.search(r"c(\d+)", run_name)
    if m:
        meta['pp_chunks'] = int(m.group(1))
    m = re.search(r"split(\d+)", run_name)
    if m:
        meta['mp_split'] = int(m.group(1))
    return meta

def aggregate(logs_dir: Path, baseline_run: str):
    base_dir = logs_dir / baseline_run
    if not base_dir.exists():
        raise FileNotFoundError(f"Baseline run not found: {base_dir}")
    base_sum = load_json(base_dir / "summary.json")
    base_loss_k = base_sum.get("loss_at_k", None)
    if base_loss_k is None:
        raise ValueError("Baseline summary.json missing loss_at_k")

    rows = []
    gpu_rows = []
    for run in sorted(os.listdir(logs_dir)):
        d = logs_dir / run
        if not d.is_dir():
            continue
        sumf = d / "summary.json"
        if not sumf.exists():
            continue
        S = load_json(sumf)
        meta = parse_meta_from_name(run)
        jsonl = d / "metrics_rank0.jsonl"
        thpt_avg = avg_throughput(jsonl) or S.get("throughput_last_epoch")

        loss_k = S.get("loss_at_k")
        wall_k = S.get("wall_time_to_k")
        strategy = S.get("parallel")
        se = ((base_loss_k - loss_k)/base_loss_k) if (loss_k is not None) else None
        goodput = (thpt_avg * se) if (thpt_avg is not None and se is not None) else None

        gsum = S.get("gpu_summary", {})
        util_avgs = [v.get("util_avg") for v in gsum.values() if v.get("util_avg") is not None]
        mem_maxs  = [v.get("mem_used_max") for v in gsum.values() if v.get("mem_used_max") is not None]
        util_mean = sum(util_avgs)/len(util_avgs) if util_avgs else None
        mem_peak  = max(mem_maxs) if mem_maxs else None

        rows.append({
            "run": run,
            "strategy": strategy,
            "pp_balance": meta.get("pp_balance"),
            "pp_chunks": meta.get("pp_chunks"),
            "mp_split": meta.get("mp_split"),
            "throughput(avg)": thpt_avg,
            "loss@K": loss_k,
            "wall_time@K(s)": wall_k,
            "GPU_util_avg(%)": util_mean,
            "GPU_mem_peak(MiB)": mem_peak,
            "SE_vs_baseline": se,
            "Goodput": goodput
        })

        for g, v in gsum.items():
            gpu_rows.append({
                "run": run, "gpu": g,
                "util_avg(%)": v.get("util_avg"),
                "mem_used_avg(MiB)": v.get("mem_used_avg"),
                "mem_used_max(MiB)": v.get("mem_used_max"),
                "mem_total(MiB)": v.get("mem_total")
            })

    out1 = logs_dir / "summary_table.csv"
    out2 = logs_dir / "gpu_utilization.csv"
    with open(out1, "w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    with open(out2, "w", newline="") as f:
        if gpu_rows:
            writer = csv.DictWriter(f, fieldnames=list(gpu_rows[0].keys()))
            writer.writeheader()
            writer.writerows(gpu_rows)

    pipes = [r for r in rows if r["strategy"] == "pipeline" and r["Goodput"] is not None]
    pipes.sort(key=lambda x: x["Goodput"], reverse=True)
    out3 = logs_dir / "best_pipeline.csv"
    with open(out3, "w", newline="") as f:
        if pipes:
            writer = csv.DictWriter(f, fieldnames=list(pipes[0].keys()))
            writer.writeheader()
            writer.writerows(pipes)

    print(f"[OK] Wrote {out1} , {out2} , {out3}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=str, default="./logs")
    ap.add_argument("--baseline", type=str, default="baseline_1gpu_bs256")
    args = ap.parse_args()
    aggregate(Path(args.logs), args.baseline)

if __name__ == "__main__":
    main()
