//! Host-side profile parser and determinism checks for the benchmark harness.

#[path = "../benches/common/mod.rs"]
mod common;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use common::{
    load_profile, parse_profile, run_deterministic, PrecisionId, ProfileCase, WorkloadKind,
};

fn profile_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benches")
        .join("profiles")
        .join(name)
}

fn valid_case(name: &str) -> &'static str {
    // Keep one canonical valid case shape and patch names in callers when needed.
    let _ = name;
    "version = 1\n\
     [case]\n\
     name = valid\n\
     dim = 8\n\
     precision = int8\n\
     kind = gemm\n\
     m = 16\n\
     n = 16\n\
     k = 16\n\
     seed = 0x1001\n"
}

#[test]
fn standard_profile_parses_and_covers_sizes_and_precisions() {
    let profile = load_profile(&profile_path("standard.profile")).expect("standard profile");
    assert!(profile.cases.len() >= 4);

    let dims: BTreeSet<usize> = profile.cases.iter().map(|case| case.dim).collect();
    let precisions: BTreeSet<&str> = profile
        .cases
        .iter()
        .map(|case| case.precision.name())
        .collect();
    assert!(dims.contains(&8), "expected dim 8 in profile");
    assert!(dims.contains(&16), "expected dim 16 in profile");
    assert!(precisions.contains("int8"), "expected int8 in profile");
    assert!(precisions.contains("int16"), "expected int16 in profile");

    let gemm_combinations: BTreeSet<(usize, &str)> = profile
        .cases
        .iter()
        .filter(|case| matches!(case.workload, WorkloadKind::Gemm { .. }))
        .map(|case| (case.dim, case.precision.name()))
        .collect();
    for dim in [8, 16] {
        for precision in ["int8", "int16"] {
            assert!(
                gemm_combinations.contains(&(dim, precision)),
                "missing GEMM case for dim={dim} precision={precision}"
            );
        }
    }

    for case in &profile.cases {
        assert!(
            common::SUPPORTED_DIMS.contains(&case.dim),
            "case `{}` has unsupported dim {}",
            case.name,
            case.dim
        );
    }
}

#[test]
fn standard_profile_is_deterministic_across_repeated_runs() {
    let profile = load_profile(&profile_path("standard.profile")).expect("standard profile");
    for case in &profile.cases {
        let first = run_deterministic(case).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let second = run_deterministic(case).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert_eq!(first, second, "case `{}` changed between runs", case.name);
        assert_eq!(first.counters, second.counters);
        assert_eq!(first.output_digest, second.output_digest);
        assert_eq!(
            first.deterministic_line(),
            second.deterministic_line(),
            "case `{}` deterministic line drifted",
            case.name
        );
        assert!(first.counters.total_cycles > 0);
        assert!(first.output_len > 0);
    }
}

#[test]
fn valid_inline_profile_parses() {
    let profile = parse_profile(valid_case("valid")).expect("valid inline profile");
    assert_eq!(profile.cases.len(), 1);
    let case = &profile.cases[0];
    assert_eq!(case.name, "valid");
    assert_eq!(case.dim, 8);
    assert_eq!(case.precision, PrecisionId::Int8);
    assert_eq!(
        case.workload,
        WorkloadKind::Gemm {
            m: 16,
            n: 16,
            k: 16
        }
    );
}

#[test]
fn rejects_unsupported_dim_fixture() {
    let error = load_profile(&profile_path("invalid_dim.profile")).expect_err("dim 12 rejected");
    assert!(
        error.contains("unsupported dim 12"),
        "unexpected error: {error}"
    );
    assert!(error.contains("supported: 4, 8, 16, 32, 64"));
}

#[test]
fn rejects_unsupported_dim_inline() {
    let text = valid_case("bad-dim").replace("dim = 8", "dim = 128");
    let error = parse_profile(&text).expect_err("dim 128 rejected");
    assert!(
        error.contains("unsupported dim 128"),
        "unexpected error: {error}"
    );
}

#[test]
fn rejects_unsupported_dim_before_dispatch() {
    let case = ProfileCase {
        name: "unsupported-dispatch".to_string(),
        dim: 12,
        precision: PrecisionId::Int8,
        workload: WorkloadKind::Gemm {
            m: 16,
            n: 16,
            k: 16,
        },
        seed: 0x1234,
    };
    let error = run_deterministic(&case).expect_err("dim 12 rejected at dispatch");
    assert!(
        error.contains("unsupported dim 12"),
        "unexpected error: {error}"
    );
}

#[test]
fn rejects_unsupported_precision_fixture() {
    let error =
        load_profile(&profile_path("invalid_precision.profile")).expect_err("int3 rejected");
    assert!(
        error.contains("unsupported precision `int3`"),
        "unexpected error: {error}"
    );
    assert!(error.contains("supported: int2, ternary, int4, int8, int16"));
}

#[test]
fn rejects_unknown_key() {
    let mut text = valid_case("unknown-key").to_string();
    text.push_str("bogus = 1\n");
    let error = parse_profile(&text).expect_err("unknown key rejected");
    assert!(
        error.contains("unknown key `bogus`"),
        "unexpected error: {error}"
    );
}

#[test]
fn rejects_duplicate_key() {
    let mut text = valid_case("duplicate-key").to_string();
    text.push_str("seed = 2\n");
    let error = parse_profile(&text).expect_err("duplicate key rejected");
    assert!(
        error.contains("duplicate key `seed`"),
        "unexpected error: {error}"
    );
}

#[test]
fn rejects_missing_key() {
    let text = valid_case("missing-key").replace("precision = int8\n", "");
    let error = parse_profile(&text).expect_err("missing precision rejected");
    assert!(
        error.contains("missing required key `precision`"),
        "unexpected error: {error}"
    );
}

#[test]
fn rejects_kind_mismatched_shape_keys() {
    let text = valid_case("mismatch").replace("kind = gemm", "kind = conv");
    let error = parse_profile(&text).expect_err("gemm shape keys rejected for conv");
    assert!(
        error.contains("`m`/`n`/`k` are only valid for kind = gemm"),
        "unexpected error: {error}"
    );
}

#[test]
fn rejects_empty_profile() {
    let error = parse_profile("# only a comment\nversion = 1\n").expect_err("empty profile");
    assert!(
        error.contains("no [case] entries"),
        "unexpected error: {error}"
    );
}
