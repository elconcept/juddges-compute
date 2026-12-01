"""Publish an experimental graph; never claim it is a sealed corpus release."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from scripts.corpus.core import sha  # noqa: E402
from scripts.corpus.release import GitHubStore  # noqa: E402


def main():
    if os.environ.get("GITHUB_REPOSITORY") != "elconcept/juddges-compute":
        raise ValueError("unexpected candidate repository")
    run = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    if not run.isdecimal() or not attempt.isdecimal():
        raise ValueError("invalid workflow run ID/attempt")
    directory = ROOT / "app/scripts/corpus/cpu-benchmark"
    graph = directory / "model/onnx/model_quint8_u8u8.onnx"
    expected = "31a95354bba92327ea360043820082efaf9eac1402fc755e49fa3d36701690aa"
    if sha(graph) != expected:
        raise ValueError("candidate graph SHA mismatch")
    # A GitHub rerun keeps run_id but changes measured timings/provenance.
    # Give each attempt its own no-overwrite experimental receipt set.
    tag = "e5-u8u8-pilot-" + run + "-" + attempt
    store = GitHubStore()
    info = store.info(tag)
    if not info or info["isDraft"]:
        for path in [graph, ROOT / "models/E5-LICENSE.txt", ROOT / "models/E5-NOTICE.md",
                     *(directory / name for name in (
                         "quantization.json", "portable-int8-4cpu.json", "precision-comparison.json"))]:
            store.put(tag, path)
        store.gh("release", "edit", tag, "-R", store.repo, "--draft=false", "--prerelease",
                 "--title", "Experimental E5 U8U8 graph — hosted CPU pilot",
                 "--notes-file", str(ROOT / "models/E5-NOTICE.md"), check=True)
        store.releases.pop(tag, None)
        store.cache.pop(tag, None)
    descriptor = store.assets(tag).get(graph.name)
    if not descriptor or descriptor["sha256"] != expected or descriptor["bytes"] != graph.stat().st_size:
        raise ValueError("published candidate bytes differ from measured graph")
    info = store.info(tag)
    report = {"schema_version": 1, "kind": "experimental-model-candidate",
              "run_id": run, "run_attempt": attempt, "compute_commit": os.environ["GITHUB_SHA"],
              "source_commit": "b6eb297ef1c869c3e0a1819a5c195033720d614f",
              "release_tag": tag, "github_native_immutable": info["isImmutable"],
              "asset": descriptor,
              "url": f"https://github.com/{store.repo}/releases/download/{tag}/{graph.name}",
              "not_evidence_of": ["sealed corpus", "legal retrieval quality", "remote query CPU qualification"]}
    (directory / "published-candidate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
