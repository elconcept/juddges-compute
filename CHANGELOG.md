# Changelog

## 2026-12-02

- Pin reviewed application 9223ed5978d550b8b52c4cd3c09f12c979661c4b and
  exercise `/health` in the query image smoke. The actual private Cloud Run
  probe received five valid embedding responses and rejected a wrong hash,
  then encountered the reserved external `/healthz` path. Fifteen focused
  API/probe tests and three smoke-validator tests passed; the new image and
  deployed private probe still require their actual runs.
- Native immutable Releases are enabled and verified for this repository.
  Census run 46804829925 is preparing sources on the unchanged frozen
  corpus/e5-v1 branch. Full CPU Map remains gated on actual Polish UI/RAG.
- Hosted run 46802730757 passed the complete stack and synthetic offsite
  restore on app f82b. Both reopened stores answered the expected queries,
  preserving all 46 physical HNSW/GIN indexes and the migration ledger.

- Pin application f82b4d22041cf0ff05c80088fcd2929ad0c7a0bb for signal-forwarding
  Meili init in Compose and both isolated restore lifecycles. Run 46800553787
  passed 99 PG/deployment tests and physical packing/restoration, then stopped
  at native activation. Local 49 tests and PID-namespace reproduction support
  the correction; the next hosted run verifies actual stop/reopen/query.
  Keep the independently passed packaged-query image pinned to 910f.

- Pin reviewed application 910f128683fe75b1c895eac415a671851af5cd4c for the
  empty PG mount ownership correction and packaged private HTTP probe. Run
  46798096790 passed 95 SQL/deployment cases and the full stack, then exposed
  the PG mount's retained root group during physical packing. Rerun the
  complete offsite path with its ownership guards preserved.
- Rebuild the query image with the public probe and fixed FP32 reference;
  verify the packaged reference in a networkless 512 MiB container without
  site packages or inference imports before the existing real HTTP smoke.
  Its short module invocation avoids the observed GCP MCP argv splitting.
- Pin application 72dab1cef3a63a934342364b0a25dfb7d50cdfec for the corrected
  isolated offsite snapshot pilot and explicit external loader connection paths.
  Run 46795515973 passed SQL contracts, all six builds and the full stack;
  its synthetic pilot exposed Docker's missing port publication on internal-only
  networks. The corrected helper retains internal networks and uses local relays.
- Rerun the Bookworm stack workflow on application 31d79f7858a239c52fefe30014c0bf944b2939fd
  after correcting the two Compose provider test fixtures exposed by run
  46794222265; production profile validation is unchanged.
- Query image run 46794222277 passed the actual isolated HTTP smoke and
  anonymous temporary-registry digest pull. Keep its tested source pin and the
  frozen corpus branch unchanged; private Cloud Run and UI/RAG remain pending.
- Pin application 671511a2273fbea1561342b6558c92b3713d2311 after publication of the reviewed
  CPU mapper, remote query service/client and ready-data snapshot pipeline.
- Build and exercise the real query container with two CPUs, four GiB and no
  network, then verify temporary anonymous image delivery and publish to GHCR.
- Run the new CPU/COPY and startup metadata privilege contracts, followed by
  an actual synthetic PostgreSQL/Meili snapshot restore on a disposable runner.
  Only its sanitized report is retained.
- Add the manual resumable CPU corpus workflow on frozen branch corpus/e5-v1;
  native immutable Releases and genuine remote query/UI/RAG gates remain.

## 2026-12-01

- Add three bounded hardware allocations to obtain an actual AVX2 CPU without
  VNNI. Ineligible CPUs skip all input/model downloads; accepted allocations
  measure the existing U8U8 graph and matched FP32, with an explicit aggregate
  failure when no target CPU completes the probe.
- Record a successful hosted Bookworm stack smoke after the Celery pipe fix.
- Add a bounded portable U8U8 pilot after the VNNI graph showed substantial
  numerical drift on the actual AVX2 runner. Reproduce the exact derived graph,
  compare with FP32 and publish only an explicitly experimental model artifact.
- Drain the complete Celery inspect output before checking for `pong`, avoiding
  a successful ping being reported as failed by an early-closing pipe.
- Add one bounded public Release storage probe before publishing corpus sources:
  native SHA verification, download roundtrip and actual immutability check.
- Start the pinned E5 CPU pilot and the separate Bookworm image build workflow
  on standard public GitHub Actions runners.
- Seed the disposable PostgreSQL test role with the test DSN password before
  integration fixtures run. This fixes the observed SCRAM authentication setup
  errors without changing the authentication policy or test assertions.
