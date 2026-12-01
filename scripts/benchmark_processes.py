#!/usr/bin/env python3
"""Measure two 2-thread embedding processes on four disjoint allowed CPUs."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import psutil


def tree_rss(pid):
    try:
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0
    total = 0
    for process in processes:
        try:
            total += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def stop_workers(processes):
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    grace = time.monotonic() + 2
    while any(p.poll() is None for p in processes) and time.monotonic() < grace:
        time.sleep(0.025)
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("--out", type=Path, default=Path("benchmark-processes.json"))
    args = parser.parse_args()
    if args.samples < 1 or not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("samples and finite timeout-seconds must be positive")
    benchmark_dir = args.benchmark_dir.resolve()
    script = benchmark_dir / "benchmark_e5.py"
    for path in [script, benchmark_dir / "sample.jsonl", benchmark_dir / "sample-stats.json"]:
        if not path.is_file():
            parser.error(f"Missing prepared benchmark input: {path}")
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 4:
        parser.error(f"Four allowed CPUs are required; available: {allowed}")
    taskset = shutil.which("taskset")
    if not taskset:
        parser.error("Linux taskset is required")
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    affinities = [allowed[:2], allowed[2:4]]
    receipts = [output.with_name(f"{output.stem}-worker{i}.json") for i in range(2)]
    logs = [output.with_name(f"{output.stem}-worker{i}.log") for i in range(2)]
    source_sha = hashlib.sha256(script.read_bytes()).hexdigest()
    commands = [[taskset, "-c", ",".join(map(str, cpus)), sys.executable, "-u", str(script),
                 "--cpus", "2", "--reuse-sample", "--samples", str(args.samples),
                 "--batches", "1", "--repeat", "1", "--out", str(receipts[i])]
                for i, cpus in enumerate(affinities)]
    processes, streams = [], []
    peak_sum, samples = 0, 0
    peak_each = [0, 0]
    status, error = "completed", None
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    began = time.monotonic()
    try:
        for i, command in enumerate(commands):
            receipts[i].unlink(missing_ok=True)  # Prevent stale results on a retry.
            streams.append(logs[i].open("wb"))
            processes.append(subprocess.Popen(command, cwd=benchmark_dir, stdout=streams[-1],
                                                stderr=subprocess.STDOUT, start_new_session=True))
        while True:
            codes = [p.poll() for p in processes]
            rss = [tree_rss(p.pid) if codes[i] is None else 0 for i, p in enumerate(processes)]
            peak_sum = max(peak_sum, sum(rss))
            peak_each = [max(a, b) for a, b in zip(peak_each, rss)]
            samples += 1
            if all(code == 0 for code in codes):
                break
            if any(code is not None and code != 0 for code in codes):
                status = "failed"
                break
            if time.monotonic() - began >= args.timeout_seconds:
                status = "timeout"
                break
            time.sleep(0.025)
    except KeyboardInterrupt:
        status, error = "interrupted", "Interrupted by caller"
    except Exception as exc:
        status, error = "failed", str(exc)
    finally:
        stop_workers(processes)
        elapsed = time.monotonic() - began
        for stream in streams:
            stream.close()
    workers = []
    if status == "completed":
        try:
            workers = [json.loads(path.read_text()) for path in receipts]
            for i, worker in enumerate(workers):
                run = worker["runs"]
                if (worker["cpu_affinity"] != affinities[i] or len(run) != 1
                        or run[0]["chunks"] != args.samples or run[0]["batch_size"] != 1):
                    raise ValueError(f"Worker {i} receipt differs from requested benchmark")
            for key in ["model", "model_revision", "model_sha256"]:
                if workers[0][key] != workers[1][key]:
                    raise ValueError(f"Worker model mismatch: {key}")
            if workers[0]["sample"]["sample_sha256"] != workers[1]["sample"]["sample_sha256"]:
                raise ValueError("Workers did not measure the same passage sample")
            if hashlib.sha256(script.read_bytes()).hexdigest() != source_sha:
                raise ValueError("Benchmark source changed while running")
        except Exception as exc:
            status, error = "failed", str(exc)
    # Keep final logs small; preserve both startup context and the last error.
    for log in logs:
        if log.exists() and log.stat().st_size > 65536:
            with log.open("rb") as stream:
                head = stream.read(16384)
                stream.seek(-32768, 2)
                tail = stream.read()
            log.write_bytes(head + b"\n[helper truncated long log]\n" + tail)
    result = {
        "schema_version": 1, "status": status, "error": error, "started_at_utc": started_utc,
        "environment": "GitHub Actions" if os.environ.get("GITHUB_ACTIONS") == "true" else "local, not GitHub Actions",
        "allowed_cpus": allowed, "worker_affinities": affinities, "commands": commands,
        "benchmark_script_sha256": source_sha, "samples_per_worker": args.samples,
        "timeout_seconds": args.timeout_seconds, "launcher_wall_seconds": elapsed,
        "exit_codes": [p.poll() for p in processes], "worker_receipts": list(map(str, receipts)),
        "worker_logs": list(map(str, logs)), "peak_sum_rss_bytes": peak_sum,
        "peak_sum_rss_mib": peak_sum / 1024**2, "peak_each_observed_rss_mib": [x / 1024**2 for x in peak_each],
        "rss_sampling_interval_seconds": 0.025, "rss_samples": samples,
        "combined_chunks": args.samples * 2 if status == "completed" else None,
        "combined_chunks_per_launcher_wall_second": args.samples * 2 / elapsed if status == "completed" else None,
        "notes": ["Full wall includes model load, warmup, embeddings, query probes and output writes.",
                  "RSS sums both process trees; shared pages can be counted twice.",
                  "Both processes benchmark the SAME sample; production assigns disjoint corpus units."]}
    if status == "completed":
        result.update(cpu_model=workers[0]["cpu_model"], model_sha256=workers[0]["model_sha256"],
                      sample_sha256=workers[0]["sample"]["sample_sha256"],
                      worker_timed_seconds=[w["runs"][0]["seconds"] for w in workers],
                      worker_timed_chunks_per_second=[w["runs"][0]["chunks_per_second"] for w in workers],
                      sum_worker_ru_maxrss_mib_upper_bound=sum(w["peak_rss_mib_process_lifetime"] for w in workers))
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": status, "receipt": str(output), "wall_seconds": elapsed,
                      "chunks_per_second": result["combined_chunks_per_launcher_wall_second"],
                      "peak_sum_rss_mib": result["peak_sum_rss_mib"]}), flush=True)
    return 0 if status == "completed" else 124 if status == "timeout" else 130 if status == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
