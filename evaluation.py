import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from nltk.translate.bleu_score import sentence_bleu
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from w3lib.html import remove_tags


class BleuScore:
    def __init__(self, w1, w2, w3, w4):
        self.weights = tuple(w for w in (w1, w2, w3, w4) if w != 0.0)

    def compute_bleu_score(self, references, predictions):
        scores = []
        for reference, prediction in zip(references, predictions):
            reference = remove_tags(reference).split()
            prediction = remove_tags(prediction).split()
            scores.append(sentence_bleu([reference], prediction, weights=self.weights))
        return scores


class SeqtoText:
    def __init__(self, vocab_dictionary, eos_token):
        self.reverse_word_map = dict(zip(vocab_dictionary.values(), vocab_dictionary.keys()))
        self.eos_token = eos_token

    def sequence_to_text(self, list_of_indices):
        words = []
        for idx in list_of_indices:
            if idx == self.eos_token:
                break
            word = self.reverse_word_map.get(idx)
            if word is not None:
                words.append(word)
        return " ".join(words)


def evaluate_performance(
    args,
    snr_list,
    model,
    test_dataset,
    channel,
    vocab,
    config,
    device,
    collate_fn,
    decode_fn,
    snr_to_noise_fn,
):
    cos_model = None
    if not args.skip_semantic_similarity:
        cos_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)
    bleu_metric = BleuScore(1, 0, 0, 0)
    seq_to_text = SeqtoText(vocab, config.eos_token_id)
    eval_dataset = test_dataset
    if args.eval_max_samples > 0:
        sample_count = min(args.eval_max_samples, len(test_dataset))
        eval_dataset = Subset(test_dataset, list(range(sample_count)))
    data_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_fn,
    )

    bleu_scores = []
    similar_scores = []
    target_embeddings = None
    cached_targets = None
    sample_info = []
    sample_rows = []
    decode_times = []
    eval_rows = []
    max_batches = None if args.eval_max_batches <= 0 else args.eval_max_batches
    max_samples_per_batch = None if args.eval_max_samples_per_batch <= 0 else args.eval_max_samples_per_batch

    model.eval()
    with torch.inference_mode():
        for snr in tqdm(snr_list, desc=f"Evaluate {channel}", total=len(snr_list)):
            predictions = []
            targets = []
            elapsed = 0.0
            decode_batches = 0

            for batch_idx, sents in enumerate(data_loader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                if max_samples_per_batch is not None:
                    sents = sents[:max_samples_per_batch]
                sents = sents.to(device, non_blocking=device.type == "cuda")
                target = sents[:, 1:]
                start_time = time.time()
                out = decode_fn(
                    model,
                    sents,
                    snr_to_noise_fn(snr),
                    config.pad_token_id,
                    config.bos_token_id,
                    channel,
                    snr=snr,
                    eos_token=config.eos_token_id,
                )
                elapsed += time.time() - start_time
                decode_batches += 1

                prediction_text = [
                    seq_to_text.sequence_to_text(item)
                    for item in out.cpu().numpy().tolist()
                ]
                target_text = [
                    seq_to_text.sequence_to_text(item)
                    for item in target.cpu().numpy().tolist()
                ]
                predictions.extend(prediction_text)
                targets.extend(target_text)
                for sample_idx, (pred_text, tgt_text) in enumerate(zip(prediction_text, target_text)):
                    eval_rows.append(
                        {
                            "channel": channel,
                            "snr": snr,
                            "batch": batch_idx,
                            "sample": sample_idx,
                            "prediction": pred_text,
                            "target": tgt_text,
                        }
                    )

                if snr in [0, 9, 18] and batch_idx in [0, len(data_loader) // 2, len(data_loader) - 1]:
                    for sample_idx in _sample_indices(len(prediction_text)):
                        sample_info.append(
                            f"{snr} - {batch_idx}\n"
                            f"Predic : {prediction_text[sample_idx]}\n"
                            f"Target : {target_text[sample_idx]}\n"
                        )
                        sample_rows.append(
                            {
                                "channel": channel,
                                "snr": snr,
                                "batch": batch_idx,
                                "sample": sample_idx,
                                "prediction": prediction_text[sample_idx],
                                "target": target_text[sample_idx],
                            }
                        )

            bleu_scores.append(np.mean(bleu_metric.compute_bleu_score(targets, predictions)) if predictions else 0.0)

            if args.skip_semantic_similarity:
                similar_scores.append(float("nan"))
            else:
                clean_predictions = [remove_tags(text) for text in predictions]
                clean_targets = [remove_tags(text) for text in targets]
                prediction_embeddings = _encode_texts(cos_model, clean_predictions, args.eval_text_batch_size, device)
                if target_embeddings is None or cached_targets != clean_targets:
                    cached_targets = clean_targets
                    target_embeddings = _encode_texts(cos_model, clean_targets, args.eval_text_batch_size, device)

                cosine_scores = F.cosine_similarity(prediction_embeddings, target_embeddings, dim=1)
                similar_scores.append(cosine_scores.mean().item())
            decode_times.append(elapsed / max(decode_batches, 1))

            print(
                f"SNR {snr} BLEU: {bleu_scores[-1]:.4f} "
                f"SIMI: {similar_scores[-1]:.4f} "
                f"batches: {decode_batches} samples: {len(predictions)}"
            )
            _save_partial_metrics(args, channel, snr_list[: len(bleu_scores)], bleu_scores, similar_scores, decode_times)
            del predictions, targets
            if device.type == "cuda":
                torch.cuda.empty_cache()

    with open(os.path.join(args.output, "Text_eval.txt"), "w") as info:
        info.write("".join(sample_info))
    if sample_rows:
        pd.DataFrame(sample_rows).to_csv(os.path.join(args.output, f"sample_predictions_{channel}.csv"), index=False)
    if eval_rows:
        pd.DataFrame(eval_rows).to_csv(os.path.join(args.output, f"eval_predictions_{channel}.csv"), index=False)

    return np.array(bleu_scores), np.array(similar_scores), decode_times


def _save_partial_metrics(args, channel, snr_values, bleu_scores, similar_scores, decode_times):
    decoder = getattr(args, "decode_strategy", "decode")
    rows = []
    for snr, bleu, sim, elapsed in zip(snr_values, bleu_scores, similar_scores, decode_times):
        rows.append(
            {
                "channel": channel,
                "snr": snr,
                "bleu": float(bleu),
                "semantic_similarity": float(sim),
                "decoder": decoder,
                "avg_decode_time_sec": elapsed,
                "partial": True,
            }
        )
    pd.DataFrame(rows).to_csv(
        os.path.join(args.output, f"eval_metrics_{channel}_{decoder}_partial.csv"),
        index=False,
    )


def _encode_texts(model, texts, batch_size, device):
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_tensor=True,
        show_progress_bar=False,
    )
    return embeddings.to(device)


def _sample_indices(length):
    if length <= 0:
        return []
    return sorted(set([0, length // 2, length - 1]))
