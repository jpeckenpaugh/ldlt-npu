# Changelog

## Unreleased

- Added checked-in workload benchmark profiles (`benches/profiles/`) with a
  zero-dependency host parser and generic DIM/precision execution in
  `benches/workloads.rs`.
- Workload cases run twice against generic scalar references and report
  deterministic outputs and simulated cycle counters separately from host
  timing; unsupported sizes, precisions, and malformed profiles fail nonzero.
- Added profile parser/determinism tests and invalid-profile fixtures.
- Added a pinned development container (`Dockerfile`, `.dockerignore`) with
  Rust, rustfmt, clippy, and the `wasm32-unknown-unknown` target, plus a CI job
  that tests and builds Wasm inside it.
- Tracked `Cargo.lock` for reproducible host/CI builds.

## 0.1.0 — 2026-12-11

- Extracted the deterministic systolic-array simulator from the Lodolite
  showcase repository into a standalone crate.
- Renamed the package to `ldlt-npu` and the library to `ldlt_npu`.
- Kept the zero-dependency, zero-allocation `no_std` core and its existing test
  and benchmark suites.
- Added public examples and a golden regression test.
