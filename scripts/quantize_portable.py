"""Reproduce one of two bounded E5 dynamic-quantization candidates offline."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import tempfile
import time

SOURCE_SHA256 = "84a4d426f7e87a6bf5bf195f0bae2c4a7d15f675b23ca96f42fab8326d7a77aa"
PINS = {"onnxruntime": "1.23.2", "onnx": "1.19.1", "protobuf": "6.33.0",
        "ml_dtypes": "0.5.3", "numpy": "2.3.5"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="pinned official FP32 ONNX graph")
    parser.add_argument("--target", type=Path, required=True, help="new, nonexistent single-file ONNX output")
    parser.add_argument("--variant", choices=["u8u8", "s8-reduce-range"], required=True)
    parser.add_argument("--receipt", type=Path, help="default: target with .quantization.json suffix")
    args = parser.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    receipt_path = args.receipt.resolve() if args.receipt else target.with_suffix(".quantization.json")
    if target.exists() or receipt_path.exists() or receipt_path in (source, target):
        raise ValueError("target and receipt must be distinct new paths")
    source_sha = sha(source)
    if source_sha != SOURCE_SHA256:
        raise ValueError("source SHA256 differs from the pinned official FP32 graph")
    pins = {name: importlib.metadata.version(name) for name in PINS}
    if pins != PINS:
        raise ValueError(f"quantizer runtime versions differ from required pins: {pins}")
    cpus = sorted(os.sched_getaffinity(0))[:4]
    if len(cpus) != 4:
        raise ValueError("this reproducible experiment requires four allowed CPUs")
    os.sched_setaffinity(0, cpus)
    os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    unsigned = args.variant == "u8u8"
    parameters = {"weight_type": "QUInt8" if unsigned else "QInt8", "per_channel": True,
                  "reduce_range": not unsigned, "op_types_to_quantize": None,
                  "extra_options": {"MatMulConstBOnly": True}, "use_external_data_format": False}
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.stem + ".", suffix=".onnx", delete=False) as out:
            temporary = Path(out.name)
        began = time.monotonic()
        quantize_dynamic(source, temporary,
                         weight_type=QuantType.QUInt8 if unsigned else QuantType.QInt8,
                         per_channel=True, reduce_range=not unsigned, op_types_to_quantize=None,
                         extra_options={"MatMulConstBOnly": True}, use_external_data_format=False)
        seconds = time.monotonic() - began
        graph = onnx.load(temporary, load_external_data=False)
        initializers = {item.name: item.data_type for item in graph.graph.initializer}
        weight_types = Counter(
            onnx.TensorProto.DataType.Name(initializers[node.input[1]])
            for node in graph.graph.node if node.op_type == "MatMulInteger"
        )
        if set(weight_types) != {"UINT8" if unsigned else "INT8"}:
            raise ValueError("generated graph does not have the requested integer MatMul weight type")
        receipt = {
            "schema_version": 1, "variant": args.variant,
            "source_sha256": source_sha, "source_bytes": source.stat().st_size,
            "model_sha256": sha(temporary), "model_bytes": temporary.stat().st_size,
            "method": "onnxruntime.quantization.quantize_dynamic", "parameters": parameters,
            "packages": pins, "python": platform.python_version(), "cpu_affinity": cpus,
            "quantization_seconds": seconds, "matmul_integer_weight_types": dict(weight_types),
            "generation_process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "qualification": "candidate only; requires numerical comparison on the target CPU and real retrieval testing",
        }
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        if target.exists():
            raise FileExistsError("target appeared during quantization; refusing to overwrite it")
        temporary.replace(target)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        with receipt_path.open("x", encoding="utf-8") as out:
            out.write(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2), flush=True)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
