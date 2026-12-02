"""Build independent BGE top-M pools from the verified ESConv train index."""

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from .io import digest, file_hash, freeze_json, freeze_jsonl, read_json, read_jsonl
from .runtime import local_tokenizer, model_fingerprint, render_turns, token_count

INDEX_VERSION = "bge-cls-l2-prefix-reply-v1"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
EXAMPLE_HEADER = "\n\nSupport examples from other conversations\n"
ELISION = "\n[example context elided]\n"


def example_text(example):
    return f'{render_turns(example["turns"], ids=False)}\nExample supportive reply: {example["reply"]}'


def display_example(example, tokenizer, budget):
    full = example_text(example)
    count = token_count(tokenizer, full)
    if count <= budget:
        return full, count, False
    tokens = tokenizer.encode(full, add_special_tokens=False, verbose=False)
    available = budget - token_count(tokenizer, ELISION) - 5
    while available > 0:
        prefix = available // 4
        tail = available - prefix
        display = tokenizer.decode(tokens[:prefix]) + ELISION + tokenizer.decode(tokens[-tail:])
        count = token_count(tokenizer, display)
        if count <= budget:
            return display, count, True
        available -= 5
    raise ValueError("Example display budget is too small")


class BGE:
    """Use the reference index's suffix window, CLS pooling and L2 normalization."""

    def __init__(self, model_path, device, batch_size=24):
        import torch
        from transformers import AutoModel

        self.model_path = Path(model_path).resolve()
        self.device = device
        self.torch = torch
        self.batch_size = batch_size
        self.dtype = torch.bfloat16 if device.startswith("cuda:") else torch.float32
        if device.startswith("cuda:") and not torch.cuda.is_available():
            raise RuntimeError("BGE BF16 requires a visible CUDA device.")
        self.tokenizer = local_tokenizer(self.model_path)
        self.model = AutoModel.from_pretrained(
            self.model_path, local_files_only=True, dtype=self.dtype, use_safetensors=True
        ).to(device).eval()

    def encode(self, texts, *, query=False, batch_guard=None):
        torch = self.torch
        prefix = self.tokenizer.encode(QUERY_INSTRUCTION, add_special_tokens=False) if query else []
        remaining = 512 - len(prefix) - self.tokenizer.num_special_tokens_to_add()
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        result = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        truncations = [False] * len(texts)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                if batch_guard is not None:
                    batch_guard()
                indices = order[start : start + self.batch_size]
                bodies = self.tokenizer(
                    [texts[i] for i in indices], add_special_tokens=False, truncation=False, verbose=False
                )["input_ids"]
                rows = []
                for index, body in zip(indices, bodies, strict=True):
                    truncations[index] = len(body) > remaining
                    inputs = self.tokenizer.build_inputs_with_special_tokens(prefix + body[-remaining:])
                    rows.append({"input_ids": inputs})
                batch = self.tokenizer.pad(rows, padding=True, pad_to_multiple_of=8, return_tensors="pt")
                batch = {key: value.to(self.device) for key, value in batch.items()}
                cls = self.model(**batch).last_hidden_state[:, 0].float()
                result[indices] = torch.nn.functional.normalize(cls, dim=1).cpu().numpy()
                if len(order) > 1000 and (start == 0 or start // self.batch_size % 25 == 0):
                    print(f"BGE embeddings {start + len(indices)}/{len(order)}", flush=True)
        return result, truncations


def load_index(path, ids, library_hash, model_path, device):
    names = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
             "vocab.txt", "special_tokens_map.json")
    hashes = {name: file_hash(Path(model_path) / name) for name in names if (Path(model_path) / name).is_file()}
    with np.load(path, allow_pickle=False) as index:
        metadata = json.loads(index["metadata"].item())
        index_ids, vectors = index["ids"].tolist(), index["vectors"]
    expected_dtype = "bfloat16" if device.startswith("cuda:") else "float32"
    if (
        metadata["corpus_sha256"] != library_hash or metadata["index_version"] != INDEX_VERSION
        or metadata["encode_dtype"] != expected_dtype or metadata["model_files_sha256"] != hashes
        or index_ids != ids or vectors.shape != (len(ids), 1024) or vectors.dtype != np.float32
        or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    ):
        raise ValueError(f"Index, train library or checkpoint do not agree: {path}")
    return vectors, metadata


def build_index(path, embedder, examples, ids, library_hash, model_path, device):
    if not path.exists():
        vectors, _ = embedder.encode([example_text(row) for row in examples])
        files = model_fingerprint(model_path)["files"]
        metadata = {
            "corpus_sha256": library_hash, "index_version": INDEX_VERSION,
            "encode_dtype": "bfloat16" if device.startswith("cuda:") else "float32",
            "model_files_sha256": {name: sha for name, sha in files.items() if name in {
                "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                "vocab.txt", "special_tokens_map.json",
            }},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as handle:
            np.savez(handle, ids=np.asarray(ids), vectors=vectors, metadata=json.dumps(metadata, sort_keys=True))
            handle.flush()
            try:
                os.link(handle.name, path)
            except FileExistsError:
                pass
    return load_index(path, ids, library_hash, model_path, device)


def freeze_pools(root, cases, *, library, library_hash, prior_index, model_root, protocol, device):
    if file_hash(library) != library_hash:
        raise ValueError("Train example library changed since source audit")
    examples = sorted(read_jsonl(library), key=lambda row: row["id"])
    ids = [row["id"] for row in examples]
    if len(set(ids)) != len(ids) or len(ids) != 10150 or any(row["split"] != "train" for row in examples):
        raise ValueError("Expected the verified 10,150-entry train-only library")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate screening IDs")
    config = protocol["inference"]
    params = protocol["retrieval"]
    model_path = Path(model_root) / config["retriever"]
    generator_tokenizer = local_tokenizer(Path(model_root) / config["generator"])
    embedder = BGE(model_path, device)
    path = Path(prior_index) if prior_index else Path(root) / "pools/index.npz"
    if prior_index:
        vectors, metadata = load_index(path, ids, library_hash, model_path, device)
    else:
        vectors, metadata = build_index(path, embedder, examples, ids, library_hash, model_path, device)
    queries, truncated = embedder.encode([render_turns(case["turns"], ids=False) for case in cases], query=True)
    displays = {}
    pools = []
    # Leave room for the shared header, three ordinal headings and separator merges.
    display_budget = (config["example_tokens"] - 48) // params["k"]
    for case, scores, was_truncated in zip(cases, queries @ vectors.T, truncated, strict=True):
        blocked = {case["source_dialogue_id"], *case["excluded_candidate_source_ids"]}
        ranking = [int(i) for i in np.argsort(-scores, kind="stable")
                   if examples[i]["source_dialogue_id"] not in blocked][:params["depth"]]
        if len(ranking) != params["depth"]:
            raise ValueError(f"Unable to retrieve requested depth for {case['id']}")
        candidates = []
        for i in ranking:
            row = examples[i]
            identifier = row["id"]
            if identifier not in displays:
                displays[identifier] = display_example(row, generator_tokenizer, display_budget)
            display, tokens, shortened = displays[identifier]
            candidates.append({
                "id": identifier, "source_dialogue_id": row["source_dialogue_id"], "bge_score": float(scores[i]),
                "display": display, "display_tokens": tokens, "display_truncated": shortened,
                "example_sha256": digest(row),
            })
        pools.append({
            "id": case["id"], "history_sha256": digest(case["turns"]), "bge_query_window_truncated": was_truncated,
            "candidates": candidates[:params["M"]], "top20": candidates,
        })
    pool_dir = Path(root) / "pools"
    freeze_jsonl(pool_dir / "fixed-pools.jsonl", pools)
    freeze_json(pool_dir / "manifest.json", {
        "index_sha256": file_hash(path), "index_metadata": metadata, "index_reused": bool(prior_index),
        "retriever_checkpoint": model_fingerprint(model_path),
        "display_token_budget": display_budget, "screen_sha256": digest(cases), "pools_sha256": digest(pools),
        "pool_size": params["M"], "pool_count": len(pools), "protocol_sha256": digest(protocol),
    })
    return pools


def load_frozen_pools(root, cases, protocol):
    directory = Path(root) / "pools"
    manifest = read_json(directory / "manifest.json")
    pools = read_jsonl(directory / "fixed-pools.jsonl")
    if manifest["pools_sha256"] != digest(pools) or manifest["screen_sha256"] != digest(cases):
        raise ValueError("Frozen screen or pool hashes differ")
    if manifest["protocol_sha256"] != digest(protocol):
        raise ValueError("Pool protocol differs")
    size = protocol["retrieval"]["M"]
    mapped = {row["id"]: row for row in pools}
    if set(mapped) != {case["id"] for case in cases} or len(mapped) != len(pools):
        raise ValueError("Pool inputs do not agree with screening inputs")
    for case in cases:
        pool = mapped[case["id"]]
        candidates = pool["candidates"]
        if (
            pool["history_sha256"] != digest(case["turns"]) or len(candidates) != size
            or pool["top20"][:size] != candidates or len({row["id"] for row in candidates}) != size
            or any(not math.isfinite(row["bge_score"]) for row in candidates)
            or any(row["source_dialogue_id"] in {case["source_dialogue_id"], *case["excluded_candidate_source_ids"]}
                   for row in pool["top20"])
        ):
            raise ValueError(f"Candidate freeze invalid: {case['id']}")
    return mapped
