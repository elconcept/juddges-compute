# JuDDGES public compute

Reproducible external compute and immutable corpus artifacts for the
[JuDDGES application fork](https://github.com/elconcept/juddges-app/tree/deploy/synology-vertex).
The goal is to use free hosted compute for preparation, embeddings and image
builds, while keeping the eventual data-serving runtime small.

## Current pilot

The CPU workflow runs one public `ubuntu-24.04` job. It checks out the exact
verified application revision, downloads checksummed public inputs and measures:

1. One ONNX Runtime process with two CPUs.
2. One process with all four public-runner CPUs.
3. Two independent processes with two disjoint CPUs each.
4. A matched 32-passage INT8/FP32 comparison on the actual runner CPU.

The 2×2 benchmark intentionally uses the same deterministic sample in both
processes. Production mapping will assign disjoint corpus units instead.
The workflow never calls an embedding API or connects to a NAS. Its only
credential is GitHub's built-in repository token, with read-only source access.

Receipts include CPU flags/affinity, source revisions, model/input hashes,
throughput, memory observations and quantization comparison. Small precision
vector files are retained so the numerical metrics can be recomputed.

The model is an experimental 768D E5 profile. It is not interchangeable with
Vertex embeddings. A production CPU run needs its own tokenizer-safe census,
immutable catalog and matching query encoder outside the NAS.

## Run and inspect

Publishing the workflow or its helper on `main` starts a bounded pilot. It can
also be run manually with 256–512 sample chunks. See the repository's Actions
tab for the actual status; a published workflow is not evidence of a passed run.

The future full mapper will use at most 20 standard hosted jobs at once,
checkpoint before the six-hour limit and persist completed units as Release
assets. Heavy initial database/index construction is intended for external
compute, followed by a sequential restore of ready-made corpus data.

## Image build and disposable stack smoke

`build-pilot.yml` checks the pinned app source against a real PostgreSQL service,
then builds six Bookworm amd64 images in parallel and tests the resulting stack
on another hosted runner. Images use `ghcr.io/elconcept/juddges-compute-*`;
`tested-images` includes the full digest references and Compose image override.

Only GitHub's built-in token is used. Newly published GHCR packages default to
private; authenticated CI pull does not establish anonymous runtime pull. No
service is deployed by this workflow.

## Executable CI: query encoder image

`query-image.yml` pins reviewed application commit `671511a2273fbea1561342b6558c92b3713d2311`.
Publishing this workflow or its helper starts one bounded public runner job;
it can also be dispatched manually. This checks the image/API candidate.
The full corpus follows its own gated workflow on the stable `corpus/e5-v1` branch.

The job fetches public sources without credentials and derives the complete
canonical configuration hash from the pinned application's `core.configuration`
and `core.digest`. It builds `app/deploy/query_encoder/Dockerfile` for
`linux/amd64`, with its SHA-checked model/tokenizer baked into the image. No
second copy of the model constants or configuration hash is maintained here.

The actual container has two allowed CPUs, a two-CPU quota, 4 GiB RAM, no swap
and no external network. A small probe runs inside it and uses localhost HTTP:
readiness and full identity, wrong-hash rejection with HTTP 409, three authored
public Polish queries, one document and a final health check. Every successful
embedding must match the complete receipt and contain a finite 768-component
unit vector. The small JSON receipt records response metadata, FP32 vector
hashes, latency, CPU flags/affinity, installed runtime versions, process RSS/HWM,
cgroup memory and the actual local image configuration digest. This probe does
not repeat the FP32 benchmark or certify retrieval quality.

Only a successful image smoke proceeds to publication. The same image is pushed
to a fresh public `ttl.sh/...:24h` repository and
`ghcr.io/elconcept/juddges-compute-queryencoder`; immutable manifest references
are added to the receipt. An anonymous digest pull is checked only for ttl.sh.
Treat ttl.sh as temporary public transport with no deletion or retention
guarantee. The GitHub token is supplied only to the GHCR publishing step;
GHCR visibility and anonymous pull remain unverified. No ADC, Google account,
cloud resource or NAS connection is used.

The Actions artifact retains the small public receipts for seven days. The
workflow does not archive durable image bytes, import an image into Artifact
Registry or deploy Cloud Run. Those subsequent steps, actual deployment CPU
qualification and the Polish UI/RAG gate remain separate from this Docker
integration result.
