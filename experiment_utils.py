import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def append_jsonl(path, record):
    ensure_dir(os.path.dirname(path))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_training_tables(output_dir, train_records, val_records):
    ensure_dir(output_dir)
    train_df = pd.DataFrame(train_records)
    val_df = pd.DataFrame(val_records)
    if not train_df.empty:
        train_df.to_csv(os.path.join(output_dir, "train_history.csv"), index=False)
    if not val_df.empty:
        val_df.to_csv(os.path.join(output_dir, "val_loss_by_snr.csv"), index=False)
    return train_df, val_df


def save_eval_table(output_dir, channel, snr_list, bleu_score, similar_score, decoder_name, decode_times=None):
    ensure_dir(output_dir)
    rows = []
    decode_times = decode_times or [None] * len(snr_list)
    for snr, bleu, sim, elapsed in zip(snr_list, bleu_score, similar_score, decode_times):
        rows.append(
            {
                "channel": channel,
                "snr": snr,
                "bleu": float(bleu),
                "semantic_similarity": float(sim),
                "decoder": decoder_name,
                "avg_decode_time_sec": elapsed,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, f"eval_metrics_{channel}_{decoder_name}.csv"), index=False)
    return df


def save_line_plot(output_path, x, series, xlabel, ylabel, title):
    ensure_dir(os.path.dirname(output_path))
    for label, values in series.items():
        plt.plot(x, values, marker="o", label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.clf()


def new_run_dir(root, name):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return ensure_dir(os.path.join(root, f"{stamp}_{name}"))
