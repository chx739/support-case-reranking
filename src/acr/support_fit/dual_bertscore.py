"""RoBERTa-large BERTScore adapter with separate base and active layer checks.

The historical standard_metrics.py intentionally remains frozen at 24 layers.
This adapter is only used by the author-compatible utterance protocol.
"""

from importlib.metadata import version
import math
import os
from pathlib import Path
import time

from ..io import digest, freeze_json, read_json
from ..runtime import model_fingerprint

BASE_LAYERS = 24
ACTIVE_LAYERS = 17
LENGTH_FIELDS = ("prediction_bert_tokens", "prediction_bert_tokens_encoded", "prediction_bert_truncated",
                 "reference_bert_tokens", "reference_bert_tokens_encoded", "reference_bert_truncated")


def validate_lengths(row):
    for prefix in ("prediction", "reference"):
        full, encoded = row.get(prefix + "_bert_tokens"), row.get(prefix + "_bert_tokens_encoded")
        if (not isinstance(full, int) or full < 2 or not isinstance(encoded, int)
                or encoded != min(full, 512) or row.get(prefix + "_bert_truncated") != (full > encoded)):
            raise ValueError("Invalid BERTScore token length audit")


def validate_layers(model):
    if model.config.num_hidden_layers != BASE_LAYERS or len(model.encoder.layer) != ACTIVE_LAYERS:
        raise RuntimeError("BERTScore requires base config=24 and active encoder=17 layers.")


def scoring_signature(model):
    return {"model_sha256": model["sha256"], "base_layers": BASE_LAYERS,
            "active_layers": ACTIVE_LAYERS, "dtype": "float32", "idf": False,
            "rescale_with_baseline": False, "all_layers": False,
            "use_fast_tokenizer": False, "tokenizer": "RobertaTokenizer",
            "bert-score": version("bert-score"), "transformers": version("transformers")}


def score(predictions, references, *, cache, model_path, device="cpu", batch_size=24, cpu_threads=4):
    if len(predictions) != len(references) or not predictions:
        raise ValueError("BERTScore requires nonempty aligned predictions and references.")
    if any(not isinstance(t, str) or not t.strip() for t in (*predictions, *references)):
        raise ValueError("BERTScore refuses missing or empty texts.")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MPLBACKEND="Agg")
    model = model_fingerprint(model_path)
    signature = scoring_signature(model)
    keys = [digest({"signature": signature, "prediction": p, "reference": r})
            for p, r in zip(predictions, references)]
    cache = Path(cache)
    values, length_audits = {}, {}
    missing = {}
    for key, prediction, reference in zip(keys, predictions, references):
        path = cache / f"{key}.json"
        if path.exists():
            row = read_json(path)
            expected = {"key": key, "signature": signature, "prediction_sha256": digest(prediction),
                        "reference_sha256": digest(reference)}
            if any(row.get(k) != v for k, v in expected.items()) or not math.isfinite(row.get("BERT17", float("nan"))):
                raise ValueError(f"Invalid BERTScore cache entry: {path}")
            validate_lengths(row)
            values[key] = row["BERT17"]
            length_audits[key] = {name: row[name] for name in LENGTH_FIELDS}
        else:
            missing[key] = (prediction, reference)
    state = {"signature": signature, "model": model, "requested_items": len(keys),
             "cache_hits": sum(k in values for k in keys), "unique_new_pairs": len(missing),
             "scorer_calls": 0, "device": device, "batch_size": batch_size}
    if missing:
        import torch
        from bert_score import BERTScorer
        from transformers import RobertaTokenizer

        torch.set_num_threads(cpu_threads)
        torch.set_float32_matmul_precision("highest")
        if device.startswith("cuda"):
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Expose exactly one available GPU for BERTScore.")
            state.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                         CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"))
        start = time.perf_counter()
        scorer = BERTScorer(model_type=str(Path(model_path).resolve()), num_layers=ACTIVE_LAYERS,
                            batch_size=batch_size, device=device, idf=False, all_layers=False,
                            rescale_with_baseline=False, use_fast_tokenizer=False)
        validate_layers(scorer._model)
        if (not isinstance(scorer._tokenizer, RobertaTokenizer)
                or scorer._tokenizer.model_max_length != 512
                or next(scorer._model.parameters()).dtype != torch.float32):
            raise RuntimeError("Unexpected BERTScore tokenizer, context length, or model dtype.")
        state.update(scorer_hash=scorer.hash, load_seconds=time.perf_counter() - start)
        from .standard_metrics import bert_lengths
        for key, (prediction, reference) in missing.items():
            pred_full, pred_encoded = bert_lengths(scorer._tokenizer, prediction)
            ref_full, ref_encoded = bert_lengths(scorer._tokenizer, reference)
            length_audits[key] = {
                "prediction_bert_tokens": pred_full, "prediction_bert_tokens_encoded": pred_encoded,
                "prediction_bert_truncated": pred_full > pred_encoded,
                "reference_bert_tokens": ref_full, "reference_bert_tokens_encoded": ref_encoded,
                "reference_bert_truncated": ref_full > ref_encoded}
        pairs = list(missing.items())
        start = time.perf_counter()
        for offset in range(0, len(pairs), batch_size):
            batch = pairs[offset:offset + batch_size]
            scores = scorer.score([v[0] for _, v in batch], [v[1] for _, v in batch],
                                  batch_size=batch_size, verbose=False)[2].tolist()
            state["scorer_calls"] += 1
            if len(scores) != len(batch) or any(not math.isfinite(s) for s in scores):
                raise RuntimeError("BERTScore returned missing or non-finite values.")
            for (key, (prediction, reference)), f1 in zip(batch, scores):
                value = 100.0 * f1
                freeze_json(cache / f"{key}.json", {"key": key, "signature": signature,
                            "prediction_sha256": digest(prediction), "reference_sha256": digest(reference),
                            "BERT17": value, **length_audits[key]})
                values[key] = value
        state["score_seconds"] = time.perf_counter() - start
        del scorer
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    state["_item_length_audits"] = [length_audits[key] for key in keys]
    return [values[key] for key in keys], state
