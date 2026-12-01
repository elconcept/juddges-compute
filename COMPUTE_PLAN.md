# External computation plan

- [x] Publish sanitized application source and pin its exact public commit.
- [x] Prepare one reproducible CPU pilot, with 2, 4 and 2×2 CPU comparisons.
- [ ] Observe a successful real hosted run and inspect its artifacts.
- [ ] Add external image build and disposable stack smoke checks.
- [ ] Freeze a CPU model/runtime/batch profile after actual hardware results.
- [ ] Before the full source-once census, publish a small public storage probe,
      download and compare its native SHA, and verify GitHub release immutability.
      If repository immutability is disabled, retain the actual failure instead
      of weakening the corpus contract or uploading the whole dataset first.
- [ ] Recompute source-once census with the exact selected tokenizer.
- [ ] Run resumable mapping with at most 20 public jobs and immutable Releases.
- [ ] Build ready-to-restore database/index artifacts on external compute.

No existing application or home-service credentials are stored in this repo.
All future status changes must distinguish preparation from actual execution.

## Observed execution

- CPU pilot started on public hosted Actions: run `46575739155`, source app
  `b6eb297ef1c869c3e0a1819a5c195033720d614f`. Completion is still pending.
- The image workflow builds six amd64 Bookworm images, publishes to GHCR and
  performs a disposable authenticated stack smoke on GitHub. It has no deploy
  step and no NAS or cloud-service credential.
- New GHCR packages default to private. The smoke checks authenticated pull;
  runtime delivery/public visibility is a later explicit step.
- Hosted contracts passed after preparing the disposable SQL role password:
  49 real PostgreSQL/RAG/COPY cases, 37 corpus cases and 13 deployment cases,
  run `46577678502`. Image build and stack smoke are still pending.
