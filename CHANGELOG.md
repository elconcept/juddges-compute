# Changelog

## 2026-12-01

- Drain the complete Celery inspect output before checking for `pong`, avoiding
  a successful ping being reported as failed by an early-closing pipe.
- Add one bounded public Release storage probe before publishing corpus sources:
  native SHA verification, download roundtrip and actual immutability check.
- Start the pinned E5 CPU pilot and the separate Bookworm image build workflow
  on standard public GitHub Actions runners.
- Seed the disposable PostgreSQL test role with the test DSN password before
  integration fixtures run. This fixes the observed SCRAM authentication setup
  errors without changing the authentication policy or test assertions.
