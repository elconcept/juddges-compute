"""Bounded hosted AVX2 measurement receipts; no model or RAG acceptance gate."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

APP_REVISION = "b6eb297ef1c869c3e0a1819a5c195033720d614f"
MODEL_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
DATA_REVISION = "440826ddcca8e6a8d8999bd4c7711a6f98d270fc"
RELEASE = "e5-u8u8-pilot-46581641661-1"
INT8_SHA = "31a95354bba92327ea360043820082efaf9eac1402fc755e49fa3d36701690aa"
FP32_SHA = "84a4d426f7e87a6bf5bf195f0bae2c4a7d15f675b23ca96f42fab8326d7a77aa"
TOKENIZER_SHA = "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"
SOURCE_SHA = "ef5a951440841b026d5cd184c0e58bb55e1eabd4868594f04fc32172096cf10d"
SAMPLE_SHA = "dc50579ca8f0f9977cc06f33b673e1be107fb9ddc17f9b77d59c453881ed2d85"
LIMITS = ["One NSA shard and three illustrative queries; no relevance labels.",
          "A measured AVX2 CPU family is not evidence for every CPU family.",
          "No full corpus, sealed corpus, remote-query deployment or UI/RAG acceptance."]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def eligible_hardware(hardware):
    return (hardware.get("machine") in ("x86_64", "amd64")
            and len(hardware.get("selected_cpus", [])) == 4
            and hardware.get("complete_cpu_flags") is True
            and "avx2" in hardware.get("common_selected_flags", [])
            and not any("vnni" in flag for flag in hardware.get("all_allowed_flags", [])))


def assess_cpu(cpuinfo, affinity, machine):
    processors = {}
    for block in cpuinfo.strip().split("\n\n"):
        fields = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
        fields = {key.strip(): value.strip() for key, value in fields.items()}
        if fields.get("processor", "").isdecimal():
            processors[int(fields["processor"])] = fields
    allowed = sorted(set(affinity))
    selected = allowed[:4]
    flag_sets = [set(processors.get(cpu, {}).get("flags", "").split()) for cpu in selected]
    observed = set().union(*(set(processors.get(cpu, {}).get("flags", "").split()) for cpu in allowed))
    result = {"machine": machine.lower(), "allowed_cpus": allowed, "selected_cpus": selected,
              "complete_cpu_flags": bool(selected) and all(cpu in processors and processors[cpu].get("flags") for cpu in allowed),
              "cpu_models": sorted({processors.get(cpu, {}).get("model name", "unknown") for cpu in selected}),
              "common_selected_flags": sorted(set.intersection(*flag_sets)) if flag_sets else [],
              "all_allowed_flags": sorted(observed),
              "vnni_flags": sorted(flag for flag in observed if "vnni" in flag)}
    result["eligible"] = eligible_hardware(result)
    result["reason"] = ("four allowed AVX2 CPUs without any VNNI flag" if result["eligible"]
                        else "requires four x86_64 CPUs with AVX2 and no VNNI on any allowed CPU")
    return result


def probe(output, slot):
    output = Path(output)
    raw = Path("/proc/cpuinfo").read_text()
    hardware = assess_cpu(raw, os.sched_getaffinity(0), platform.machine())
    hardware.update(schema_version=1, slot=slot,
                    run_id=os.getenv("GITHUB_RUN_ID"), run_attempt=os.getenv("GITHUB_RUN_ATTEMPT"),
                    compute_revision=os.getenv("GITHUB_SHA"), app_revision=APP_REVISION)
    write_json(output / "cpu-hardware.json", hardware)
    (output / "runner-cpuinfo.txt").write_text(raw)
    for command, name in ((["lscpu"], "runner-lscpu.txt"), (["free", "-b"], "runner-memory.txt")):
        result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=True)
        (output / name).write_text(result.stdout)
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as target:
            target.write("eligible=" + str(hardware["eligible"]).lower() + "\n")
    print(json.dumps({"eligible": hardware["eligible"], "cpu_models": hardware["cpu_models"],
                      "vnni_flags": hardware["vnni_flags"], "reason": hardware["reason"]}))


def download(benchmark_dir, hardware_path):
    if not eligible_hardware(read_json(hardware_path)):
        raise ValueError("ineligible hardware: no model or input download is allowed")
    directory = Path(benchmark_dir)
    spec = importlib.util.spec_from_file_location("pinned_download_inputs", directory / "download_inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model_base = "https://huggingface.co/intfloat/multilingual-e5-base/resolve/" + MODEL_REVISION
    inputs = [
        (f"https://github.com/elconcept/juddges-compute/releases/download/{RELEASE}/model_quint8_u8u8.onnx",
         "model/onnx/model_quint8_u8u8.onnx", INT8_SHA),
        (model_base + "/onnx/model.onnx", "model/onnx/model.onnx", FP32_SHA),
        (model_base + "/tokenizer.json", "model/tokenizer.json", TOKENIZER_SHA),
        (f"https://huggingface.co/datasets/JuDDGES/juddges-pl/resolve/{DATA_REVISION}/data/nsa-00045.parquet",
         "nsa-00045.parquet", SOURCE_SHA),
    ]
    receipts = [module.get(url, directory / name, checksum) for url, name, checksum in inputs]
    write_json(directory / "download-receipts.json", receipts)


def verify_sample(directory):
    directory = Path(directory)
    details = read_json(directory / "sample-stats.json")
    actual = hashlib.sha256((directory / "sample.jsonl").read_bytes()).hexdigest()
    if actual != SAMPLE_SHA or details["sample_sha256"] != SAMPLE_SHA or details["sample_count"] != 256:
        raise ValueError("sample differs from the original pinned 256-passage sample")


def checked_metrics(directory, hardware):
    verify_sample(directory)
    if (directory / "app-source-revision.txt").read_text().strip() != APP_REVISION:
        raise ValueError("benchmark source revision differs")
    for name, count, checksum in (("avx2-int8-4cpu", 256, INT8_SHA),
                                  ("precision-int8-4cpu", 32, INT8_SHA),
                                  ("precision-fp32-4cpu", 32, FP32_SHA)):
        report = read_json(directory / (name + ".json"))
        if not (report["model_sha256"] == checksum and report["model_revision"] == MODEL_REVISION
                and report["sample"]["sample_sha256"] == SAMPLE_SHA
                and report["sample"]["sample_count"] == 256
                and report["measured_sample_count"] == count and report["requested_cpus"] == 4
                and report["cpu_affinity"] == hardware["selected_cpus"]
                and report["intra_op_threads"] == 4 and report["inter_op_threads"] == 1
                and report["providers"] == ["CPUExecutionProvider"]
                and report["dimensions"] == 768 and report["truncation"] is False
                and report["passage_prefix"] == "passage: " and report["query_prefix"] == "query: "
                and "avx2" in report["cpu_flags"].split()
                and not any("vnni" in flag for flag in report["cpu_flags"].split())
                and len(report["runs"]) == 1 and report["runs"][0]["batch_size"] == 1
                and report["runs"][0]["repeat"] == 0 and report["runs"][0]["chunks"] == count):
            raise ValueError("benchmark receipt differs from the required AVX2/batch-one/sample contract")
    comparison = read_json(directory / "precision-comparison.json")
    if not (comparison["sample_sha256"] == SAMPLE_SHA
            and comparison["passages_cosine_same_text"]["n"] == 32
            and comparison["queries_cosine_same_text"]["n"] == 9
            and comparison["int8_final_batch_size"] == comparison["fp32_final_batch_size"] == 1):
        raise ValueError("matched numerical comparison is incomplete")
    for name, checksum in comparison["vector_files_sha256"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != checksum:
            raise ValueError("numerical comparison vector checksum differs")
    timed = read_json(directory / "avx2-int8-4cpu.json")
    return {"chunks_per_second": timed["runs"][0]["chunks_per_second"],
            "query_warm_latency_seconds": timed["query_warm_latency_seconds"],
            **{key: comparison[key] for key in ("passages_cosine_same_text", "queries_cosine_same_text",
               "three_query_top10_set_overlap_against_same_small_sample")}}


def collect(benchmark_dir, output, slot, job_status):
    directory, output = Path(benchmark_dir), Path(output)
    hardware = read_json(output / "cpu-hardware.json")
    result = {"schema_version": 1, "slot": slot, "hardware": hardware,
              "status": "failed", "rag_ui_accepted": False, "limitations": LIMITS}
    if directory.is_dir():
        patterns = ["avx2-int8-4cpu*.json", "avx2-int8-4cpu*-vectors.npy", "precision-*.json",
                    "precision-*-vectors.npy", "sample-stats.json", "download-receipts.json",
                    "packages.txt", "app-source-revision.txt", "source-sha256.txt"]
        for pattern in patterns:
            for path in directory.glob(pattern):
                shutil.copyfile(path, output / path.name)
    if job_status == "success":
        if not eligible_hardware(hardware):
            result["status"] = "skipped-ineligible"
        else:
            try:
                result["metrics"] = checked_metrics(directory, hardware)
                result["status"] = "measured"
            except (ValueError, KeyError, OSError) as exc:
                result["error"] = str(exc)
    else:
        result["error"] = "measurement job ended with status " + job_status
    write_json(output / "probe-result.json", result)
    return result["status"] != "failed"


def aggregate(input_dir, output, job_result):
    records, errors = [], []
    for path in sorted(Path(input_dir).glob("*/probe-result.json")):
        try:
            records.append(read_json(path))
        except (ValueError, OSError):
            errors.append("unreadable job receipt: " + path.parent.name)
    if sorted(record.get("slot", -1) for record in records) != [1, 2, 3]:
        errors.append("expected exactly one receipt from each of the three bounded jobs")
    if job_result != "success":
        errors.append("matrix job result: " + job_result)
    measured = []
    for record in records:
        eligible = eligible_hardware(record.get("hardware", {}))
        if record.get("status") == "measured" and eligible and record.get("metrics"):
            measured.append(record)
        elif record.get("status") != "skipped-ineligible" or eligible:
            errors.append("failed or inconsistent measurement in slot " + str(record.get("slot")))
    if not measured:
        errors.append("no eligible AVX2 runner without VNNI completed the measurement")
    report = {"schema_version": 1, "kind": "avx2-without-vnni-hosted-measurement",
              "avx2_measurement_complete": bool(measured) and not errors,
              "measured_slots": [record["slot"] for record in measured],
              "sample_sha256": SAMPLE_SHA, "model_sha256": INT8_SHA,
              "rag_ui_accepted": False, "errors": errors, "jobs": records, "limitations": LIMITS}
    output = Path(output)
    write_json(output / "aggregate.json", report)
    lines = ["# AVX2 without VNNI probe", "",
             "Measurement complete." if report["avx2_measurement_complete"] else "**AVX2 qualification unavailable: workflow failed.**",
             "", "Numerical measurements only; no model, legal-retrieval or UI/RAG acceptance is recorded.", "",
             "| Slot | CPU | Result | Chunks/s | Passage cosine mean | Query cosine mean |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for record in records:
        metrics = record.get("metrics", {})
        cpu = ", ".join(record.get("hardware", {}).get("cpu_models", ["unknown"]))
        cells = (record.get("slot"), cpu,
            record.get("status"), metrics.get("chunks_per_second", "—"),
            metrics.get("passages_cosine_same_text", {}).get("mean", "—"),
            metrics.get("queries_cosine_same_text", {}).get("mean", "—"))
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    lines += ["", *("- " + error for error in errors), "", *LIMITS]
    summary = "\n".join(lines) + "\n"
    (output / "summary.md").write_text(summary)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as target:
            target.write(summary)
    print(json.dumps({key: report[key] for key in ("avx2_measurement_complete", "measured_slots", "rag_ui_accepted", "errors")}))
    return report["avx2_measurement_complete"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--slot", type=int, choices=(1, 2, 3), required=True)
    p = sub.add_parser("download")
    p.add_argument("--benchmark-dir", type=Path, required=True)
    p.add_argument("--hardware", type=Path, required=True)
    p = sub.add_parser("verify-sample")
    p.add_argument("--benchmark-dir", type=Path, required=True)
    p = sub.add_parser("collect")
    p.add_argument("--benchmark-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--slot", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--job-status", required=True)
    p = sub.add_parser("aggregate")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--job-result", required=True)
    args = parser.parse_args()
    if args.command == "probe":
        probe(args.output, args.slot)
    elif args.command == "download":
        download(args.benchmark_dir, args.hardware)
    elif args.command == "verify-sample":
        verify_sample(args.benchmark_dir)
    elif args.command == "collect":
        return 0 if collect(args.benchmark_dir, args.output, args.slot, args.job_status) else 1
    elif args.command == "aggregate":
        return 0 if aggregate(args.input, args.output, args.job_result) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
