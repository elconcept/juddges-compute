"""Run inside the isolated image; emit a small, public HTTP smoke receipt.

Only four authored public examples are encoded. This is an image/API check,
not an INT8/FP32 comparison, Cloud Run qualification or retrieval assessment.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import struct
import sys
import time
import urllib.error
import urllib.request

EXAMPLES = (
    ("query", "Czy organ administracji może odmówić udostępnienia informacji publicznej?"),
    ("query", "Kiedy następuje przedawnienie zobowiązania podatkowego?"),
    ("query", "Kiedy rażące naruszenie prawa uzasadnia stwierdzenie nieważności decyzji?"),
    ("document", "Sąd administracyjny uchylił zaskarżoną decyzję. Organ nie wyjaśnił istotnych okoliczności sprawy i nie odniósł się do dowodów przedstawionych przez stronę."),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_health(status, value, cfg, config_hash):
    expected = {"schema_version": 1, "status": "ready", "config_hash": config_hash,
                "model": cfg["model"], "profile": cfg["profile"], "dimensions": cfg["dimensions"]}
    require(status == 200 and isinstance(value, dict) and set(value) == set(expected), "invalid health response")
    require(all(type(value[k]) is type(v) and value[k] == v for k, v in expected.items()), "health identity mismatch")


def validate_embedding(status, value, task, cfg, config_hash):
    expected = {"schema_version": 1, "config_hash": config_hash, "model": cfg["model"],
                "profile": cfg["profile"], "task": task, "dimensions": cfg["dimensions"],
                "truncated": False, "encoding": "float32"}
    require(status == 200 and isinstance(value, dict)
            and set(value) == {*expected, "token_count", "embedding"}, "invalid embedding response")
    require(all(type(value[k]) is type(v) and value[k] == v for k, v in expected.items()), "embedding identity mismatch")
    require(type(value["token_count"]) is int and 1 <= value["token_count"] <= cfg["max_tokens"], "invalid token count")
    vector = value["embedding"]
    require(isinstance(vector, list) and len(vector) == cfg["dimensions"], "invalid vector dimensions")
    require(all(type(v) in (float, int) and math.isfinite(v) for v in vector), "invalid vector components")
    norm = math.hypot(*vector)
    require(abs(norm - 1) <= 0.00001, "invalid vector norm")
    packed = struct.pack(f"<{len(vector)}f", *vector)
    return {"receipt": {k: v for k, v in value.items() if k != "embedding"},
            "vector": {"components": len(vector), "l2_norm": norm,
                       "float32_le_sha256": hashlib.sha256(packed).hexdigest()}}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def http_json(path, payload=None, *, timeout=30):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    request = urllib.request.Request("http://127.0.0.1:8080" + path, data=body,
                                     headers={"Content-Type": "application/json"} if body else {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        response = opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        raw = response.read(64 * 1024 + 1)
        require(len(raw) <= 64 * 1024, "HTTP response exceeded 64 KiB")
        return response.status, json.loads(raw)


def kernel_value(name):
    path = Path("/sys/fs/cgroup") / name
    return path.read_text().strip() if path.is_file() else None


def server_metrics():
    status = dict(line.split(":", 1) for line in Path("/proc/1/status").read_text().splitlines())
    fields = Path("/proc/1/stat").read_text().rsplit(")", 1)[1].split()
    return {
        "server_current_rss_bytes": int(status["VmRSS"].split()[0]) * 1024,
        "server_peak_rss_bytes": int(status["VmHWM"].split()[0]) * 1024,
        "server_cpu_seconds": (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK"),
        "cgroup_current_bytes": int(kernel_value("memory.current")),
        "cgroup_peak_bytes": int(kernel_value("memory.peak")) if kernel_value("memory.peak") else None,
        "cgroup_memory_events": dict((k, int(v)) for k, v in (row.split() for row in kernel_value("memory.events").splitlines())),
    }


def hardware():
    affinity = sorted(os.sched_getaffinity(0))
    quota, period = map(int, kernel_value("cpu.max").split())
    memory_limit = int(kernel_value("memory.max"))
    require(len(affinity) == 2 and quota == 2 * period, "container must have exactly two allowed CPUs and a two-CPU quota")
    require(memory_limit == 4 * 1024**3 and kernel_value("memory.swap.max") == "0", "container must have 4 GiB RAM and no swap")
    models, flags = set(), []
    for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
        row = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
        row = {k.strip(): v.strip() for k, v in row.items()}
        if int(row.get("processor", "-1")) in affinity:
            models.add(row.get("model name", "unknown"))
            flags.append(set(row.get("flags", "").split()))
    require(bool(models) and len(flags) == 2, "CPU inventory unavailable")
    os_release = dict(line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line)
    require(os_release.get("VERSION_CODENAME", "").strip('"') == "bookworm", "image is not Bookworm")
    require(platform.machine() == "x86_64", "image is not linux/amd64")
    return {"architecture": platform.machine(), "models": sorted(models),
            "flags": sorted(set.intersection(*flags)), "allowed_cpus": affinity,
            "cpu_quota_us": quota, "cpu_period_us": period, "memory_limit_bytes": memory_limit,
            "swap_limit_bytes": 0, "os_codename": "bookworm"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-config-hash", required=True)
    parser.add_argument("--app-sha", required=True)
    parser.add_argument("--image-id", required=True)
    args = parser.parse_args()
    report = {"schema_version": 1, "status": "failed", "source_commit": args.app_sha,
              "local_image_config_digest": args.image_id,
              "scope": "Actual isolated Docker HTTP smoke; no FP32 comparison, Cloud Run or RAG qualification",
              "inputs": "Four authored public examples; no private data", "requests": []}
    try:
        require(bool(re.fullmatch(r"[0-9a-f]{40}", args.app_sha)), "invalid application commit")
        require(bool(re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_id)), "invalid local image identity")
        from scripts.corpus.core import configuration, digest
        from scripts.corpus.cpu_e5 import MODEL

        cfg = configuration(MODEL)
        config_hash = digest(cfg)
        require(config_hash == args.expected_config_hash, "source and baked canonical profiles differ")
        report["config_hash"] = config_hash
        report["assets"] = {key: cfg[key] for key in ("model_sha256", "tokenizer_sha256")}
        report["hardware"] = hardware()
        versions = {name: importlib.metadata.version(name) for name in ("onnxruntime", "tokenizers", "numpy", "starlette", "uvicorn")}
        require(all(versions[name] == cfg[name + "_version"] for name in ("onnxruntime", "tokenizers", "numpy")), "runtime differs from canonical profile")
        report["runtime"] = {"python": platform.python_version(), "packages": versions}

        started = time.monotonic()
        deadline = started + 120
        while True:
            try:
                status, health = http_json("/healthz", timeout=2)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                status, health = 0, None
            if status == 200:
                validate_health(status, health, cfg, config_hash)
                break
            require(time.monotonic() < deadline, "encoder did not become ready within 120 seconds")
            time.sleep(0.5)
        report["readiness_wait_seconds"] = time.monotonic() - started
        report["health_before"] = health
        report["metrics_after_ready"] = server_metrics()

        wrong_hash = ("0" if config_hash[0] != "0" else "1") + config_hash[1:]
        status, error = http_json("/v1/embedding", {"schema_version": 1, "config_hash": wrong_hash,
                                                  "task": "query", "text": EXAMPLES[0][1]})
        require(status == 409 and error == {"schema_version": 1, "error": "config_mismatch"}, "wrong hash was not rejected with 409")
        report["wrong_hash"] = {"http_status": status, "response": error}
        for task, text in EXAMPLES:
            started = time.monotonic()
            status, value = http_json("/v1/embedding", {"schema_version": 1, "config_hash": config_hash,
                                                      "task": task, "text": text})
            elapsed = time.monotonic() - started
            result = validate_embedding(status, value, task, cfg, config_hash)
            report["requests"].append({"task": task, "text": text, "http_status": status,
                                       "elapsed_seconds": elapsed, **result})
        status, health = http_json("/healthz", timeout=2)
        validate_health(status, health, cfg, config_hash)
        report["health_after"] = health
        report["metrics_after_requests"] = server_metrics()
        require(report["metrics_after_requests"]["cgroup_memory_events"]["oom_kill"] == 0, "container reported an OOM kill")
        report["memory_scope"] = "Server RSS/HWM from /proc/1; cgroup memory includes the small HTTP probe process"
        report["status"] = "passed"
    except Exception as error:
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
