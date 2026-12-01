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
