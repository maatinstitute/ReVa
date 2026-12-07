# Changelog

## 0.2.0 — 2026-12-08

- Adds numeric parity with explicit absolute and relative tolerances and native preprocessing/action-boundary comparison.
- Validates fixed action-chunk schedules and records predicted and planned horizons.
- Adds optional model-neutral task-conditioning fields and input identity evidence.
- Validates each dispatched action vector using the existing action contract.
- Declares recurrent state-update semantics, enforces observation ingest lifecycle, and adds controlled history-dependence probes.
- Preserves the public model-neutral adapter API; native benchmark and physical action semantics still require independent qualification.

## 0.1.1 — 2026-11-13

- Standardizes the public brand as ReVa.
- Documents `import reva as rv` as the concise Python convention.
- Keeps the PyPI distribution, import namespace, and CLI lowercase as `reva`.

## 0.1.0 — 2026-11-11

First public tagged research release.

- Provides deterministic campaign planning, paired evaluation, evidence ledgers,
  replay, and artifact verification for embodied-AI studies.
- Includes explicit refinement/refresh and RoboPAD analysis boundaries.
- Preserves simulator, policy, benchmark, and official scoring authority with
  their native owners.
- Verified locally with 765 tests and 27 subtests on Python 3.13.

This source-available release uses the Research Use License 1.1. It does not
claim native model qualification, physical-robot validation, or official
benchmark scoring.
