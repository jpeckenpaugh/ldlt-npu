//! Manual workload benchmark harness (no external dependencies).
//!
//! Run with `cargo bench --bench workloads` to use the checked-in default
//! profile (`benches/profiles/standard.profile`), or pass
//! `--profile <path>` to select another profile.
//!
//! Each profile case is executed twice. Both simulator runs must agree with
//! each other and with a naive scalar reference for the case's precision and
//! array size before any host timing is reported. The deterministic report
//! contains outputs (via digest) and simulated cycle counters; host wall-clock
//! timing is printed separately and is expected to vary between runs.

#[path = "common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};

use common::{
    load_profile, run_deterministic, time_case, timing_line, RunReport, DETERMINISTIC_HEADER,
    TIMING_HEADER,
};

fn default_profile_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benches")
        .join("profiles")
        .join("standard.profile")
}

fn print_help() {
    println!(
        r#"ldlt-npu workload benchmark harness

Usage: cargo bench --bench workloads -- [OPTIONS]

Options:
  --profile <path>       Profile file to run (default: benches/profiles/standard.profile)
  --deterministic-only   Print only the deterministic report and skip timing
  -h, --help             Show this help

Supported dims: 4, 8, 16, 32, 64
Supported precisions: int2, ternary, int4, int8, int16"#
    );
}

struct Options {
    profile: PathBuf,
    deterministic_only: bool,
}

fn parse_args() -> Result<Option<Options>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut profile = None;
    let mut deterministic_only = false;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--profile" => {
                index += 1;
                let value = args
                    .get(index)
                    .ok_or_else(|| "--profile requires a path".to_string())?;
                if profile.is_some() {
                    return Err("--profile was supplied more than once".to_string());
                }
                profile = Some(PathBuf::from(value));
            }
            "--deterministic-only" => {
                deterministic_only = true;
            }
            // Cargo passes `--bench` to `harness = false` bench binaries.
            "--bench" => {}
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            other => {
                return Err(format!(
                    "unknown argument `{other}` (run with --help for usage)"
                ));
            }
        }
        index += 1;
    }
    Ok(Some(Options {
        profile: profile.unwrap_or_else(default_profile_path),
        deterministic_only,
    }))
}

fn run() -> Result<(), String> {
    let options = match parse_args()? {
        Some(options) => options,
        None => return Ok(()),
    };
    let profile = load_profile(&options.profile)?;

    // Validate and run every case twice before printing anything, so an
    // invalid or non-deterministic profile fails before partial reporting.
    let mut reports: Vec<RunReport> = Vec::with_capacity(profile.cases.len());
    for case in &profile.cases {
        let report =
            run_deterministic(case).map_err(|error| format!("case `{}`: {error}", case.name))?;
        reports.push(report);
    }

    println!("ldlt-npu workload profile: {}", options.profile.display());
    println!(
        "Each case ran twice; outputs and simulated counters matched both runs and the scalar reference."
    );
    println!("{DETERMINISTIC_HEADER}");
    for report in &reports {
        println!("{}", report.deterministic_line());
    }

    if options.deterministic_only {
        return Ok(());
    }

    println!();
    println!("{TIMING_HEADER}");
    println!(
        "{:<28} {:>4} {:<8} {:<9} {:>6} {:>11} {:>11} {:>10} {:>10} {:>10} {:>8} {:>8}",
        "Case",
        "DIM",
        "Prec",
        "Shape",
        "Tiles",
        "Compute Cyc",
        "Total Cyc",
        "Virt us",
        "Host Ref us",
        "Sim us",
        "Util %",
        "CmpUtil%",
    );
    for (case, report) in profile.cases.iter().zip(&reports) {
        let (host, sim) =
            time_case(case).map_err(|error| format!("case `{}`: {error}", case.name))?;
        println!("{}", timing_line(report, host, sim));
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
