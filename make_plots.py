#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, os, pandas as pd
import matplotlib.pyplot as plt

def _ensure_outdir(p):
    os.makedirs(p, exist_ok=True)

def load_csvs(summary_csv, best_csv, gpu_csv):
    s = pd.read_csv(summary_csv)
    b = pd.read_csv(best_csv) if os.path.exists(best_csv) else pd.DataFrame()
    g = pd.read_csv(gpu_csv)
    return s, b, g

def pick_representative_run(summary_df, best_df, strategy: str, baseline_run_hint: str = None):
    df = summary_df[summary_df['strategy'] == strategy].copy()
    if df.empty:
        return None
    if strategy == 'pipeline':
        if not best_df.empty and 'run' in best_df.columns:
            return str(best_df.iloc[0]['run'])
        if 'Goodput' in df.columns and df['Goodput'].notna().any():
            return str(df.sort_values('Goodput', ascending=False).iloc[0]['run'])
        return str(df.iloc[0]['run'])
    if strategy == 'data':
        if baseline_run_hint and baseline_run_hint in set(df['run'].astype(str)):
            return baseline_run_hint
        candidates = df['run'].astype(str).tolist()
        for name in candidates:
            if 'baseline' in name.lower():
                return name
        if 'wall_time@K(s)' in df.columns and df['wall_time@K(s)'].notna().any():
            return str(df.sort_values('wall_time@K(s)').iloc[0]['run'])
        return str(df.iloc[0]['run'])
    if strategy == 'model':
        if 'Goodput' in df.columns and df['Goodput'].notna().any():
            return str(df.sort_values('Goodput', ascending=False).iloc[0]['run'])
        return str(df.iloc[0]['run'])
    return None

def plot_gpu_metrics_one_run(gpu_df, summary_df, run_name, outdir, title_prefix):
    srow = summary_df[summary_df['run'] == run_name]
    strategy = srow['strategy'].iloc[0] if not srow.empty else 'unknown'
    df = gpu_df[gpu_df['run'] == run_name].copy()
    if df.empty:
        return None
    # x: gpu id
    x = df['gpu'].astype(str).tolist()
    util = df['util_avg(%)'].tolist()
    mem_peak = df['mem_used_max(MiB)'].tolist()

    fig, ax1 = plt.subplots()
    ax1.set_title(f"{title_prefix} [{strategy}] - {run_name}")
    ax1.set_xlabel("GPU")
    ax1.set_ylabel("Utilization (%)")
    ax1.bar(x, util, label="util_avg(%)")
    # twin axis for memory peak
    ax2 = ax1.twinx()
    ax2.set_ylabel("Mem peak (MiB)")
    ax2.plot(x, mem_peak, marker='o', label="mem_peak(MiB)")
    # simple legends (two axes)
    lines_labels = [ax.get_legend_handles_labels() for ax in [ax1, ax2]]
    lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
    ax1.legend(lines, labels, loc="best")

    outfile = os.path.join(outdir, f"gpu_{strategy}_{run_name}.png")
    plt.tight_layout()
    plt.savefig(outfile, dpi=160)
    plt.close(fig)
    return outfile

def plot_loss_wall_one_run(summary_df, run_name, outdir, title_prefix):
    row = summary_df[summary_df['run'] == run_name]
    if row.empty:
        return None
    strategy = row['strategy'].iloc[0]
    loss_k = float(row['loss@K'].iloc[0]) if pd.notna(row['loss@K'].iloc[0]) else None
    wall = float(row['wall_time@K(s)'].iloc[0]) if pd.notna(row['wall_time@K(s)'].iloc[0]) else None
    if loss_k is None or wall is None:
        return None

    fig, ax1 = plt.subplots()
    ax1.set_title(f"{title_prefix} [{strategy}] - {run_name}")
    ax1.set_xlabel("K point")
    ax1.set_ylabel("Loss@K")
    ax1.bar(["K"], [loss_k], label="Loss@K")
    ax2 = ax1.twinx()
    ax2.set_ylabel("Wall time to K (s)")
    ax2.plot(["K"], [wall], marker='o', label="Wall@K (s)")
    lines_labels = [ax.get_legend_handles_labels() for ax in [ax1, ax2]]
    lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
    ax1.legend(lines, labels, loc="best")

    outfile = os.path.join(outdir, f"loss_wall_{strategy}_{run_name}.png")
    plt.tight_layout()
    plt.savefig(outfile, dpi=160)
    plt.close(fig)
    return outfile

def plot_pipeline_grid(summary_df, outdir):
    pdf = summary_df[summary_df['strategy'] == 'pipeline'].copy()
    if pdf.empty:
        return None
    # Build label "b{balance}-c{chunks}" if available, else use run name
    def make_label(r):
        b = str(r['pp_balance']) if 'pp_balance' in r and pd.notna(r['pp_balance']) else None
        c = str(int(r['pp_chunks'])) if 'pp_chunks' in r and pd.notna(r['pp_chunks']) else None
        if b and c:
            return f"b{b.replace(',','-')}-c{c}"
        if c:
            return f"c{c}-{r['run']}"
        return str(r['run'])
    pdf['label'] = pdf.apply(make_label, axis=1)
    pdf = pdf.sort_values('Goodput', ascending=False)

    fig, ax = plt.subplots()
    ax.set_title("Pipeline configs — Goodput (sorted)")
    ax.set_xlabel("config")
    ax.set_ylabel("Goodput")
    ax.bar(pdf['label'].tolist(), pdf['Goodput'].tolist())
    ax.tick_params(axis='x', rotation=45)

    outfile = os.path.join(outdir, "pipeline_configs_goodput.png")
    plt.tight_layout()
    plt.savefig(outfile, dpi=160)
    plt.close(fig)
    return outfile

def emit_summary_table(summary_df, baseline_run, pipeline_run, model_run, outdir):
    cols = ['run','strategy','throughput(avg)','loss@K','wall_time@K(s)','SE_vs_baseline','Goodput']
    sel = summary_df[summary_df['run'].isin([baseline_run, pipeline_run, model_run])][cols].copy()
    outcsv = os.path.join(outdir, "BPM_summary_table.csv")
    sel.to_csv(outcsv, index=False)
    return outcsv, sel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, help="Path to summary_table.csv")
    ap.add_argument("--best", required=False, default="", help="Path to best_pipeline.csv")
    ap.add_argument("--gpu", required=True, help="Path to gpu_utilization.csv")
    ap.add_argument("--outdir", default="./plots", help="Output directory for figures")
    ap.add_argument("--baseline_run", default="baseline_1gpu_bs256", help="Run name for baseline if multiple exist")
    args = ap.parse_args()

    _ensure_outdir(args.outdir)
    s, b, g = load_csvs(args.summary, args.best, args.gpu)

    # pick representative runs
    baseline_run = pick_representative_run(s, b, 'data', baseline_run_hint=args.baseline_run)
    pipeline_run = pick_representative_run(s, b, 'pipeline')
    model_run    = pick_representative_run(s, b, 'model')

    # GPU metrics (3 figures)
    f1 = plot_gpu_metrics_one_run(g, s, baseline_run, args.outdir, "GPU util & mem peak")
    f2 = plot_gpu_metrics_one_run(g, s, pipeline_run, args.outdir, "GPU util & mem peak")
    f3 = plot_gpu_metrics_one_run(g, s, model_run,    args.outdir, "GPU util & mem peak")

    # Loss@K & Wall@K (3 figures)
    f4 = plot_loss_wall_one_run(s, baseline_run, args.outdir, "Loss@K & Wall@K")
    f5 = plot_loss_wall_one_run(s, pipeline_run, args.outdir, "Loss@K & Wall@K")
    f6 = plot_loss_wall_one_run(s, model_run,    args.outdir, "Loss@K & Wall@K")

    # BPM summary table
    outcsv, sel = emit_summary_table(s, baseline_run, pipeline_run, model_run, args.outdir)

    # Pipeline grid comparison (1 figure)
    f7 = plot_pipeline_grid(s, args.outdir)

    print("[Done] Figures:")
    for f in [f1,f2,f3,f4,f5,f6,f7]:
        if f: print("  -", f)
    print("[Done] Table:", outcsv)

    # Optionally display a condensed summary on stdout
    with pd.option_context('display.width', 120):
        print(sel)

if __name__ == "__main__":
    main()
