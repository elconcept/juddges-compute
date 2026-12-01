# Changelog

## 2026-12-01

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
