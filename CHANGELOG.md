# Changelog

## 0.1.0 — 2026-12-11

- Extracted the deterministic systolic-array simulator from the Lodolite
  showcase repository into a standalone crate.
- Renamed the package to `ldlt-npu` and the library to `ldlt_npu`.
- Kept the zero-dependency, zero-allocation `no_std` core and its existing test
  and benchmark suites.
- Added public examples and a golden regression test.
