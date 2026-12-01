# Changelog

## 0.1.2 — 2026-11-30

- Stage JSON/HTML report pairs before publication, back up existing destinations, and roll back in reverse order on ordinary failures. Retain named recovery backups when rollback fails; no crash-atomicity guarantee is made.

## Unreleased

## 0.2.0 — 2026-11-30

- Add `StepContract.run_step(loss, zero_grad=True)` as a thin convenience wrapper with explicit-wrapper event/report parity; gradient accumulation remains caller-declared.
- Add runnable freezing and accumulation examples, exact-update/RNG/sticky-ERROR regression coverage, and pytest-based CI test discovery.
- Trigger CI for `v*` tags and include the examples and new tests in source distributions.

## 0.1.1 — 2026-11-28

- Align public governance, bilingual quickstarts, issue templates, documentation validation, and support text.
- Add explicit training-event evidence and reviewed optimizer/parameter ownership checks.
- Pin external CI Actions to immutable commits.
- Current source version. Publication status and supported environments are documented in [README.md](README.md).

## 0.1.0

- Initial scoped training-step contract release.
