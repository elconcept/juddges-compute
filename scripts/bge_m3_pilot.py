#!/usr/bin/env python3
"""bge-m3 CPU pilot for GHA: official BAAI FP32 ONNX + dynamic int8.

Sample: chunks (1800B window, 160B overlap, char-sliced approximation of the
census chunker) from JuDDGES/juddges-pl rev 440826d, court + nsa.
Pooling: CLS token + L2 norm (FlagEmbedding / TEI dense behaviour), no prefix.
"""
import json, os, time
import numpy as np

REV = "440826ddcca8e6a8d8999bd4c7711a6f98d270fc"
MODEL_REV = "5617a9f61b028005a4858fdac845db406aefb181"
N_SMALL, N_BIG = 512, 5000

def chunks_from(text, out, cap):
    b = text.encode("utf-8", "ignore")
    step = 1800 - 160
    for i in range(0, max(len(b) - 200, 1), step):
        c = b[i:i + 1800].decode("utf-8", "ignore").strip()
        if len(c) > 200:
            out.append(c)
        if len(out) >= cap:
            return

def load_sample():
    from huggingface_hub import hf_hub_download, list_repo_files
    import pyarrow.parquet as pq
    files = list_repo_files("JuDDGES/juddges-pl", repo_type="dataset", revision=REV)
    court = sorted(f for f in files if "pl-court" in f and f.endswith(".parquet"))[:1]
    nsa = sorted(f for f in files if "pl-nsa" in f and f.endswith(".parquet"))[:1]
    small, big = [], []
    for f, cap in [(court[0], N_SMALL // 2), (nsa[0], N_SMALL // 2)]:
        p = hf_hub_download("JuDDGES/juddges-pl", f, repo_type="dataset", revision=REV)
        t = pq.read_table(p, columns=["full_text"]).column(0).to_pylist()
        got = []
        for txt in t:
            if txt:
                chunks_from(txt, got, cap)
            if len(got) >= cap:
                break
        small += got[:cap]
        for txt in t:
            if txt:
                chunks_from(txt, big, N_BIG)
            if len(big) >= N_BIG:
                break
    return small[:N_SMALL], big[:N_BIG]

def encode(sess, tok, texts, batch):
    outs = []
    for i in range(0, len(texts), batch):
        encs = tok.encode_batch(texts[i:i + batch])
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        names = {x.name for x in sess.get_inputs()}
        feed = {k: v for k, v in feed.items() if k in names}
        y = sess.run(None, feed)[0]
        v = y[:, 0, :].astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        outs.append(v)
    return np.vstack(outs)

def main():
    t0 = time.time()
    from huggingface_hub import hf_hub_download
    paths = {}
    for f in ["onnx/model.onnx", "onnx/model.onnx_data", "tokenizer.json"]:
        paths[f] = hf_hub_download("BAAI/bge-m3", f, revision=MODEL_REV)
    dl_s = time.time() - t0
    import shutil
    model_dir = os.path.abspath("bge-m3-model")
    os.makedirs(model_dir, exist_ok=True)
    for f in ["onnx/model.onnx", "onnx/model.onnx_data"]:
        dst = os.path.join(model_dir, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copyfile(paths[f], dst)  # dereference HF cache symlink
    paths["onnx/model.onnx"] = os.path.join(model_dir, "model.onnx")
    from onnxruntime.quantization import quantize_dynamic, QuantType
    int8_path = os.path.join(model_dir, "model_int8.onnx")
    tq = time.time()
    quantize_dynamic(paths["onnx/model.onnx"], int8_path, weight_type=QuantType.QInt8)
    quant_s = time.time() - tq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(paths["tokenizer.json"])
    tok.enable_truncation(max_length=512)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    small, big = load_sample()
    import onnxruntime as ort
    res = {"model": "BAAI/bge-m3", "model_rev": MODEL_REV, "dim": 1024,
           "pooling": "cls+l2", "prefix": None, "download_s": round(dl_s, 1),
           "quantize_s": round(quant_s, 1), "n_small": len(small), "n_big": len(big),
           "fp32_bytes": os.path.getsize(paths["onnx/model.onnx_data"]),
           "int8_bytes": os.path.getsize(int8_path), "runs": {}}
    vecs = {}
    for name, path in [("fp32", paths["onnx/model.onnx"]), ("int8", int8_path)]:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        ts = time.time()
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        load_s = time.time() - ts
        encode(sess, tok, small[:32], 8)  # warmup
        for label, texts, batch in [("small512_b8", small, 8), ("big5000_b16", big, 16)]:
            if name == "fp32" and label == "big5000_b16":
                texts, label = big[:1000], "big1000_b16"
            t = time.time()
            v = encode(sess, tok, texts, batch)
            dt = time.time() - t
            res["runs"][f"{name}_{label}"] = {
                "chunks": len(texts), "seconds": round(dt, 2),
                "chunks_per_hour": round(len(texts) / dt * 3600)}
            if label == "small512_b8":
                vecs[name] = v
        res["runs"][f"{name}_load_s"] = round(load_s, 2)
    cos = np.sum(vecs["fp32"] * vecs["int8"], axis=1)
    res["cosine_int8_vs_fp32"] = {"mean": float(cos.mean()), "min": float(cos.min()),
                                  "median": float(np.median(cos)),
                                  "share_gt_0999": float((cos > 0.999).mean())}
    np.save("bge-m3-pilot-int8-vectors.npy", vecs["int8"].astype(np.float16))
    res["artifact_vectors_bytes"] = os.path.getsize("bge-m3-pilot-int8-vectors.npy")
    with open("bge-m3-pilot.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
