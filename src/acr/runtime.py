"""Local greedy BF16 inference with complete-message cache records."""

import gc
import time
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from .io import digest, file_hash, freeze_json, freeze_jsonl, read_json


@lru_cache(maxsize=8)
def local_tokenizer(model_path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, local_files_only=True)


def render_turns(turns, ids=True):
    lines = []
    for turn in turns:
        label = "User" if turn["speaker"] == "user" else "Supporter"
        if ids:
            label += f" [{turn['id']}]"
        lines.append(f"{label}: {turn['text']}")
    return "\n".join(lines)


def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False, verbose=False))


def prompt_messages(prompt, system=None):
    if isinstance(prompt, list):
        return prompt
    messages = [{"role": "user", "content": prompt}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return messages


@lru_cache(maxsize=8)
def model_fingerprint(model_path):
    path = Path(model_path).resolve()
    files = {
        file.name: file_hash(file)
        for file in sorted(path.iterdir())
        if file.is_file() and (
            file.suffix in {".json", ".safetensors", ".model"} or
            file.name in {"merges.txt", "vocab.txt", "chat_template.jinja"}
        )
    }
    if not any(name.endswith(".safetensors") for name in files):
        raise ValueError(f"Missing checkpoint weights at {path}")
    return {"path": str(path), "sha256": digest(files), "files": files}


class Engine:
    def __init__(self, root, model_root, config, device, *, warmup=False):
        self.root = Path(root)
        self.paths = {role: Path(model_root) / config[role] for role in ("generator", "judge")}
        self.device = device
        self.batch_size = config["batch"]
        self.model = None
        self.loaded_role = None
        self.warmup = warmup
        self.runtime = {name: version(name) for name in ("torch", "transformers", "tokenizers", "accelerate", "safetensors")}

    def _hardware(self):
        import torch

        if not self.device.startswith("cuda:") or not torch.cuda.is_available():
            raise RuntimeError("Local BF16 runs require a visible CUDA device. Check nvidia-smi on the host.")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The CUDA device must support BF16.")
        props = torch.cuda.get_device_properties(self.device)
        return {"gpu": props.name, "capability": [props.major, props.minor], "cuda": torch.version.cuda,
                "total_memory": props.total_memory}

    def release(self):
        if self.model is not None:
            import torch

            self.model = None
            self.loaded_role = None
            gc.collect()
            torch.cuda.empty_cache()

    def _load(self, role):
        import torch
        from transformers import AutoModelForCausalLM

        if self.loaded_role != role:
            self.release()
            self.model = AutoModelForCausalLM.from_pretrained(
                self.paths[role], local_files_only=True, use_safetensors=True,
                dtype=torch.bfloat16, device_map={"": self.device}, attn_implementation="sdpa"
            ).eval()
            self.loaded_role = role

    def _execute(self, role, tokenizer, chunk):
        import torch

        self._load(role)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        batch = tokenizer.pad({"input_ids": [row[2] for row in chunk]}, return_tensors="pt", padding=True).to(self.device)
        eos = self.model.generation_config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **batch, max_new_tokens=chunk[0][1]["max_new_tokens"], do_sample=False,
                temperature=None, top_k=None, top_p=None, pad_token_id=tokenizer.pad_token_id,
            )
        generated = output[:, batch.input_ids.shape[1]:].tolist()
        wall = time.perf_counter() - start
        batch_key = digest([row[0] for row in chunk])
        for (key, request, input_ids), tokens in zip(chunk, generated, strict=True):
            stop = next((i for i, token in enumerate(tokens) if token in eos_ids), len(tokens))
            raw = tokenizer.decode(tokens[:stop], skip_special_tokens=True).strip()
            record = {
                "request": request, "raw": raw, "cache_key": key, "input_tokens": len(input_ids),
                "output_tokens": stop, "status": "ok" if raw else "empty",
                "truncated": stop == len(tokens) and stop >= request["max_new_tokens"],
                "batch_key": batch_key, "batch_wall_s": wall, "batch_size": len(chunk),
            }
            yield key, record

    def infer(self, phase, inputs, role="generator", *, max_tokens, cache_namespace=None):
        """Consume a key-to-messages mapping. Resume phases with identical requests."""
        if not inputs:
            return {}
        hardware = self._hardware()
        fingerprint = model_fingerprint(self.paths[role])
        tokenizer = local_tokenizer(self.paths[role])
        requests, mapping = {}, {}
        for label, messages in inputs.items():
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            request = {
                "format": 1, "checkpoint": fingerprint["sha256"], "messages": messages,
                "chat_ids_sha256": digest(ids), "max_new_tokens": max_tokens, "batch": self.batch_size,
                "precision": "bfloat16", "decoding": "greedy/sdpa/left", "hardware": hardware,
                "runtime": self.runtime,
                "generation_config_sha256": fingerprint["files"].get("generation_config.json"),
            }
            if cache_namespace is not None:
                request["cache_namespace"] = cache_namespace
            key = digest(request)
            requests.setdefault(key, (key, request, ids))
            mapping[label] = key
        phase_dir = self.root / "requests" / phase
        freeze_json(phase_dir / "checkpoint.json", fingerprint)
        freeze_jsonl(phase_dir / "mapping.jsonl", [{"id": name, "cache_key": key} for name, key in mapping.items()])
        paths = {key: self.root / "cache" / key[:2] / f"{key}.json" for key in requests}
        allocation = phase_dir / "allocation.json"
        if not allocation.exists():
            freeze_json(allocation, {"misses": [key for key in requests if not paths[key].exists()]})
        original_misses = read_json(allocation)["misses"]
        missing = [request for key, request in requests.items() if not paths[key].exists()]
        if missing:
            self._load(role)
            if self.warmup:
                # Warm up one real request shape without consuming its cache entry.
                key, request, ids = missing[0]
                list(self._execute(role, tokenizer, [(key, {**request, "max_new_tokens": 2}, ids)]))
                self.warmup = False
            for start in range(0, len(missing), self.batch_size):
                for key, record in self._execute(role, tokenizer, missing[start:start + self.batch_size]):
                    freeze_json(paths[key], record)
                print(f"{phase} {min(start + self.batch_size, len(missing))}/{len(missing)} new requests", flush=True)
        records = {key: read_json(path) for key, path in paths.items()}
        for key, record in records.items():
            if digest(record["request"]) != key or record["cache_key"] != key:
                raise ValueError(f"Cache request mismatch for {key}")
        executed = [records[key] for key in original_misses]
        batches = {row["batch_key"]: row["batch_wall_s"] for row in executed}
        batch_wall = sum(batches.values())
        output_tokens = sum(row["output_tokens"] for row in executed)
        freeze_json(phase_dir / "timing.json", {
            "logical_requests": len(mapping), "distinct_requests": len(requests), "executed": len(executed),
            "input_tokens": sum(row["input_tokens"] for row in executed), "output_tokens": output_tokens,
            "batch_wall_s": batch_wall, "requests_per_s": len(executed) / batch_wall if batch_wall else None,
            "output_tokens_per_s": output_tokens / batch_wall if batch_wall else None,
            "truncated": sum(row["truncated"] for row in executed),
            "empty": sum(row["status"] == "empty" for row in executed),
        })
        return {label: records[key] for label, key in mapping.items()}
