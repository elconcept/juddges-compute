# Changelog

## 2026-12-01

- Start the pinned E5 CPU pilot and the separate Bookworm image build workflow
  on standard public GitHub Actions runners.
- Seed the disposable PostgreSQL test role with the test DSN password before
  integration fixtures run. This fixes the observed SCRAM authentication setup
  errors without changing the authentication policy or test assertions.
