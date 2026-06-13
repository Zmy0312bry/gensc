import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Collect GenSC/CA-GenSC experiment metrics.")
    parser.add_argument("--runs_root", default="runs", help="Root directory containing run outputs.")
    parser.add_argument("--output", default="runs/summary", help="Directory for merged CSV files and figures.")
    return parser.parse_args()


def infer_method(run_dir):
    name = run_dir.name
    if name.startswith("original"):
        return "Original GenSC"
    if name.startswith("multi"):
        return "Multi-channel GenSC"
    if name.startswith("channel_aware"):
        return "Channel-aware GenSC"
    if name.startswith("ca"):
        return "Full CA-GenSC"
    return name


def main():
    args = parse_args()
    runs_root = Path(args.runs_root)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for csv_path in runs_root.rglob("eval_metrics_*.csv"):
        df = pd.read_csv(csv_path)
        df["run_dir"] = str(csv_path.parent)
        df["method"] = infer_method(csv_path.parent)
        frames.append(df)

    if not frames:
        raise SystemExit(f"No eval_metrics_*.csv files found under {runs_root}")

    merged = pd.concat(frames, ignore_index=True)
    merged.to_csv(out_dir / "all_eval_metrics.csv", index=False)

    for metric, ylabel in [
        ("bleu", "BLEU"),
        ("semantic_similarity", "Semantic Similarity"),
        ("avg_decode_time_sec", "Average Decode Time (s/batch)"),
    ]:
        metric_df = merged.dropna(subset=[metric])
        for channel, ch_df in metric_df.groupby("channel"):
            plt.figure(figsize=(7, 4.5))
            for label, group in ch_df.groupby(["method", "decoder"]):
                legend = f"{label[0]} / {label[1]}"
                group = group.sort_values("snr")
                plt.plot(group["snr"], group[metric], marker="o", label=legend)
            plt.xlabel("SNR (dB)")
            plt.ylabel(ylabel)
            plt.title(f"{ylabel} under {channel} Channel")
            plt.grid(True, alpha=0.3)
            plt.legend(fontsize=8)
            plt.tight_layout()
            plt.savefig(out_dir / f"{metric}_{channel}.png", dpi=220)
            plt.close()

    low_snr = merged[merged["snr"].isin([0, 3, 6])]
    low_snr.to_csv(out_dir / "low_snr_rows.csv", index=False)

    print(f"Saved merged results and figures to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
