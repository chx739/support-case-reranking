"""Launch resumable, single-device workers for the standard support-fit benchmark."""

import argparse
import csv
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from ..io import freeze_json, read_json
from ..run import DEFAULT_MODEL_ROOT
from .runner import utc_now
from .standard_benchmark import PARENT, ROOT


def available_devices(indices):
    flags = "--format=csv,noheader,nounits"
    fields = "index,uuid,name,memory.used,memory.free"
    # A just-exited worker's context can remain visible until the driver's next sample.
    deadline = time.monotonic() + 24
    while True:
        result = subprocess.check_output(["nvidia-smi", f"--query-gpu={fields}", flags], text=True)
        table = {int(row[0]): row for row in csv.reader(result.splitlines(), skipinitialspace=True)}
        processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", flags], text=True)
        busy = set(processes.strip().splitlines())
        available = []
        for index in indices:
            gpu = table.get(index)
            if gpu is None:
                raise ValueError(f"Physical GPU {index} does not exist.")
            if gpu[1] in busy or int(gpu[4]) < 22500:
                continue
            available.append({"index": index, "uuid": gpu[1], "name": gpu[2],
                              "used_mib_before": int(gpu[3]), "free_mib_before": int(gpu[4])})
        if len(available) == len(indices):
            return available
        if time.monotonic() >= deadline:
            free = {gpu["index"] for gpu in available}
            raise RuntimeError(f"GPU devices still occupied or low on memory: {sorted(set(indices) - free)}.")
        time.sleep(2)


def execute_stage(root, phase, stage, command, env, devices=()):
    directory = root / "schedule" / phase
    done = directory / f"{stage}.json"
    if done.exists():
        print(f"{phase}/{stage}: previous execution complete", flush=True)
        return
    logs = directory / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    started_at = utc_now()
    attempt = time.time_ns()
    jobs = []
    with ExitStack() as stack:
        for slot, device in enumerate(devices or (None,)):
            worker_env = dict(env)
            if device is not None:
                worker_env["CUDA_VISIBLE_DEVICES"] = device["uuid"]
            else:
                worker_env["CUDA_VISIBLE_DEVICES"] = ""
            log = logs / f"{stage}-{attempt}-{slot}.log"
            out = stack.enter_context(log.open("w", encoding="utf-8"))
            process = subprocess.Popen([*command, "--slot", str(slot), stage], env=worker_env,
                                       stdout=out, stderr=subprocess.STDOUT)
            jobs.append((process, log))
        failures = [(process.wait(), str(log)) for process, log in jobs]
    if any(status for status, _ in failures):
        raise RuntimeError(f"{phase}/{stage} failed. See per-worker logs: {failures}")
    record = {"phase": phase, "stage": stage, "started_at_utc": started_at, "finished_at_utc": utc_now(),
              "wall_seconds": time.perf_counter() - started, "devices": list(devices),
              "logs": [str(log.relative_to(root)) for _, log in jobs]}
    freeze_json(done, record)
    print(f"{phase}/{stage}: {record['wall_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--phase", choices=("smoke24", "valid"), required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True, help="Idle physical GPU indices from nvidia-smi")
    args = parser.parse_args()
    protocol = read_json(args.run / "protocol.json")
    config = protocol["smoke" if args.phase == "smoke24" else "full"]
    if len(args.gpus) != config["shards"] or len(set(args.gpus)) != config["shards"]:
        parser.error(f"This phase requires {config['shards']} different physical GPUs.")
    if args.phase == "valid" and not (args.run / "verification/smoke24.json").exists():
        parser.error("Run and verify smoke24 before launching valid.")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "2", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    command = [sys.executable, "-m", "acr.support_fit.standard_benchmark", "--run", str(args.run),
               "--parent", str(args.parent), "--models", str(args.models), "--phase", args.phase]
    if args.phase == "smoke24":
        execute_stage(args.run, args.phase, "prepare", command, env)
        if not (args.run / "schedule" / args.phase / "pools.json").exists():
            execute_stage(args.run, args.phase, "pools", command, env, available_devices(args.gpus[:1]))
    for stage in ("precache", "ranks", "join-ranks", "replies", "join-replies", "verify"):
        if (args.run / "schedule" / args.phase / f"{stage}.json").exists():
            continue
        devices = available_devices(args.gpus) if stage in ("precache", "ranks", "replies") else ()
        execute_stage(args.run, args.phase, stage, command, env, devices)
    if args.phase == "valid":
        execute_stage(args.run, args.phase, "cost", command, env)
        execute_stage(args.run, args.phase, "check-parent", command, env)


if __name__ == "__main__":
    main()
