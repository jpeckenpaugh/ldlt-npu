//! Host-side support for the workload benchmark profile harness.
//!
//! Everything in this module runs on the host with `std`. It never enters the
//! `#![no_std]`, zero-dependency library crate. The profile parser is
//! hand-written so the benchmarks keep working on the Rust 1.70 MSRV without
//! adding dev-dependencies.

#![allow(dead_code)]

use core::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use ldlt_npu::{
    conv3x3, gemm_i8, Counters, Int16, Int2, Int4, Int8, Precision, Ternary, VirtualNpu, CYCLE_NS,
};

/// Array edge lengths documented as supported by the library.
pub const SUPPORTED_DIMS: [usize; 5] = [4, 8, 16, 32, 64];
/// Number of host samples used for the timing median.
pub const RUNS: usize = 5;

/// Runtime precision selector used by profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionId {
    /// INT2 (`[-2, 1]`, `i32` accumulator).
    Int2,
    /// Ternary (`{-1, 0, 1}`, `i32` accumulator).
    Ternary,
    /// INT4 (`[-8, 7]`, `i32` accumulator).
    Int4,
    /// INT8 (`[-128, 127]`, `i32` accumulator).
    Int8,
    /// INT16 (`[-32768, 32767]`, `i64` accumulator).
    Int16,
}

impl PrecisionId {
    /// Lower-case profile name.
    pub fn name(self) -> &'static str {
        match self {
            PrecisionId::Int2 => "int2",
            PrecisionId::Ternary => "ternary",
            PrecisionId::Int4 => "int4",
            PrecisionId::Int8 => "int8",
            PrecisionId::Int16 => "int16",
        }
    }

    /// Parse a profile precision name.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.to_ascii_lowercase().as_str() {
            "int2" => Ok(PrecisionId::Int2),
            "ternary" => Ok(PrecisionId::Ternary),
            "int4" => Ok(PrecisionId::Int4),
            "int8" => Ok(PrecisionId::Int8),
            "int16" => Ok(PrecisionId::Int16),
            _ => Err(format!(
                "unsupported precision `{value}` (supported: int2, ternary, int4, int8, int16)"
            )),
        }
    }
}

/// Workload shape for one profile case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadKind {
    /// Row-major GEMM `m x k` by `k x n`.
    Gemm {
        /// Output rows.
        m: usize,
        /// Output columns.
        n: usize,
        /// Reduction length.
        k: usize,
    },
    /// Valid 3x3 convolution over an `h x w` image.
    Conv {
        /// Image height (at least 3).
        h: usize,
        /// Image width (at least 3).
        w: usize,
    },
}

impl WorkloadKind {
    /// Stable profile kind label.
    pub fn label(self) -> &'static str {
        match self {
            WorkloadKind::Gemm { .. } => "gemm",
            WorkloadKind::Conv { .. } => "conv",
        }
    }

    /// Stable shape description used in reports.
    pub fn shape(self) -> String {
        match self {
            WorkloadKind::Gemm { m, n, k } => format!("{m}x{n}x{k}"),
            WorkloadKind::Conv { h, w } => format!("{h}x{w}"),
        }
    }
}

/// One validated profile entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileCase {
    /// Unique case name.
    pub name: String,
    /// Square array edge length.
    pub dim: usize,
    /// Element precision.
    pub precision: PrecisionId,
    /// Workload kind and shape.
    pub workload: WorkloadKind,
    /// Deterministic operand seed.
    pub seed: u64,
}

/// A validated profile containing at least one case.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    /// Cases in profile order.
    pub cases: Vec<ProfileCase>,
}

#[derive(Default)]
struct Builder {
    name: Option<String>,
    dim: Option<usize>,
    precision: Option<PrecisionId>,
    kind: Option<String>,
    m: Option<usize>,
    n: Option<usize>,
    k: Option<usize>,
    h: Option<usize>,
    w: Option<usize>,
    seed: Option<u64>,
}

fn parse_usize(key: &str, value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|_| format!("invalid integer for `{key}`: `{value}`"))
}

fn parse_u64(key: &str, value: &str) -> Result<u64, String> {
    if let Some(hex) = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid seed for `{key}`: `{value}`"))
    } else {
        value
            .parse::<u64>()
            .map_err(|_| format!("invalid integer for `{key}`: `{value}`"))
    }
}

impl Builder {
    fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        let duplicate = |key: &str| format!("duplicate key `{key}`");
        match key {
            "name" => {
                if self.name.is_some() {
                    return Err(duplicate(key));
                }
                if value.is_empty() {
                    return Err("`name` must not be empty".to_string());
                }
                self.name = Some(value.to_string());
            }
            "dim" => {
                if self.dim.is_some() {
                    return Err(duplicate(key));
                }
                let dim = parse_usize(key, value)?;
                if !SUPPORTED_DIMS.contains(&dim) {
                    return Err(format!(
                        "unsupported dim {dim} (supported: 4, 8, 16, 32, 64)"
                    ));
                }
                self.dim = Some(dim);
            }
            "precision" => {
                if self.precision.is_some() {
                    return Err(duplicate(key));
                }
                self.precision = Some(PrecisionId::parse(value)?);
            }
            "kind" => {
                if self.kind.is_some() {
                    return Err(duplicate(key));
                }
                let kind = value.to_ascii_lowercase();
                if kind != "gemm" && kind != "conv" {
                    return Err(format!(
                        "unsupported kind `{value}` (supported: gemm, conv)"
                    ));
                }
                self.kind = Some(kind);
            }
            "m" => {
                if self.m.is_some() {
                    return Err(duplicate(key));
                }
                let parsed = parse_usize(key, value)?;
                if parsed == 0 {
                    return Err("`m` must be greater than zero".to_string());
                }
                self.m = Some(parsed);
            }
            "n" => {
                if self.n.is_some() {
                    return Err(duplicate(key));
                }
                let parsed = parse_usize(key, value)?;
                if parsed == 0 {
                    return Err("`n` must be greater than zero".to_string());
                }
                self.n = Some(parsed);
            }
            "k" => {
                if self.k.is_some() {
                    return Err(duplicate(key));
                }
                let parsed = parse_usize(key, value)?;
                if parsed == 0 {
                    return Err("`k` must be greater than zero".to_string());
                }
                self.k = Some(parsed);
            }
            "h" => {
                if self.h.is_some() {
                    return Err(duplicate(key));
                }
                let parsed = parse_usize(key, value)?;
                if parsed < 3 {
                    return Err("`h` must be at least 3 for a valid 3x3 convolution".to_string());
                }
                self.h = Some(parsed);
            }
            "w" => {
                if self.w.is_some() {
                    return Err(duplicate(key));
                }
                let parsed = parse_usize(key, value)?;
                if parsed < 3 {
                    return Err("`w` must be at least 3 for a valid 3x3 convolution".to_string());
                }
                self.w = Some(parsed);
            }
            "seed" => {
                if self.seed.is_some() {
                    return Err(duplicate(key));
                }
                self.seed = Some(parse_u64(key, value)?);
            }
            other => {
                return Err(format!(
                "unknown key `{other}` (allowed: name, dim, precision, kind, m, n, k, h, w, seed)"
            ))
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<ProfileCase, String> {
        let name = self.name.ok_or("missing required key `name`")?;
        let dim = self.dim.ok_or("missing required key `dim`")?;
        let precision = self.precision.ok_or("missing required key `precision`")?;
        let kind = self.kind.ok_or("missing required key `kind`")?;
        let seed = self.seed.ok_or("missing required key `seed`")?;
        let workload = match kind.as_str() {
            "gemm" => {
                if self.h.is_some() || self.w.is_some() {
                    return Err("`h`/`w` are only valid for kind = conv".to_string());
                }
                WorkloadKind::Gemm {
                    m: self.m.ok_or("missing required key `m` for kind = gemm")?,
                    n: self.n.ok_or("missing required key `n` for kind = gemm")?,
                    k: self.k.ok_or("missing required key `k` for kind = gemm")?,
                }
            }
            "conv" => {
                if self.m.is_some() || self.n.is_some() || self.k.is_some() {
                    return Err("`m`/`n`/`k` are only valid for kind = gemm".to_string());
                }
                WorkloadKind::Conv {
                    h: self.h.ok_or("missing required key `h` for kind = conv")?,
                    w: self.w.ok_or("missing required key `w` for kind = conv")?,
                }
            }
            other => return Err(format!("unsupported kind `{other}`")),
        };
        Ok(ProfileCase {
            name,
            dim,
            precision,
            workload,
            seed,
        })
    }
}

/// Parse a profile from text. Only `version = 1` (optional, before cases) and
/// repeated `[case]` sections are accepted.
pub fn parse_profile(text: &str) -> Result<Profile, String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut cases: Vec<ProfileCase> = Vec::new();
    let mut current: Option<Builder> = None;
    let mut version_seen = false;

    for (index, raw) in lines.iter().enumerate() {
        let line_no = index + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[case]" {
            if let Some(builder) = current.take() {
                let case = builder
                    .finish()
                    .map_err(|e| format!("line {line_no}: {e}"))?;
                if cases.iter().any(|existing| existing.name == case.name) {
                    return Err(format!(
                        "line {line_no}: duplicate case name `{}`",
                        case.name
                    ));
                }
                cases.push(case);
            }
            current = Some(Builder::default());
            continue;
        }
        if line.starts_with('[') {
            return Err(format!(
                "line {line_no}: unknown section `{line}` (only [case] is supported)"
            ));
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| format!("line {line_no}: expected `key = value`, found `{line}`"))?;
        let key = key.trim();
        let value = value.trim();
        if key.is_empty() {
            return Err(format!("line {line_no}: empty key"));
        }
        if current.is_none() {
            if key == "version" {
                if version_seen {
                    return Err(format!("line {line_no}: duplicate key `version`"));
                }
                if value != "1" {
                    return Err(format!(
                        "line {line_no}: unsupported profile version `{value}` (expected 1)"
                    ));
                }
                version_seen = true;
                continue;
            }
            return Err(format!(
                "line {line_no}: key `{key}` outside a [case] section"
            ));
        }
        current
            .as_mut()
            .expect("current case builder")
            .set(key, value)
            .map_err(|e| format!("line {line_no}: {e}"))?;
    }

    if let Some(builder) = current.take() {
        let line_no = lines.len().max(1);
        let case = builder
            .finish()
            .map_err(|e| format!("line {line_no}: {e}"))?;
        if cases.iter().any(|existing| existing.name == case.name) {
            return Err(format!(
                "line {line_no}: duplicate case name `{}`",
                case.name
            ));
        }
        cases.push(case);
    }
    if cases.is_empty() {
        return Err("profile contains no [case] entries".to_string());
    }
    Ok(Profile { cases })
}

/// Load and validate a profile file.
pub fn load_profile(path: &Path) -> Result<Profile, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read profile `{}`: {e}", path.display()))?;
    parse_profile(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Deterministic counter/report snapshot for one executed case.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunReport {
    /// Profile case name.
    pub name: String,
    /// Array edge length.
    pub dim: usize,
    /// Precision identifier.
    pub precision: PrecisionId,
    /// Workload shape.
    pub workload: WorkloadKind,
    /// Number of output elements.
    pub output_len: usize,
    /// FNV-1a digest of all output values as little-endian `i64`.
    pub output_digest: u64,
    /// Simulated counters from the first run.
    pub counters: Counters,
    /// `DIM * DIM`, from `VirtualNpu::<DIM, P>::MACS_PER_CYCLE`.
    pub macs_per_cycle: u64,
    /// `3 * DIM - 1`, from `VirtualNpu::<DIM, P>::COMPUTE_CYCLES`.
    pub compute_cycles_per_tile: u64,
}

impl RunReport {
    /// Stable one-line deterministic report suitable for diffing.
    pub fn deterministic_line(&self) -> String {
        format!(
            "case={} dim={} precision={} kind={} shape={} outputs={} digest={:016x} load_cycles={} compute_cycles={} total_cycles={} stall_cycles={} useful_macs={} raw_macs={} weight_bytes_loaded={}",
            self.name,
            self.dim,
            self.precision.name(),
            self.workload.label(),
            self.workload.shape(),
            self.output_len,
            self.output_digest,
            self.counters.load_cycles,
            self.counters.compute_cycles,
            self.counters.total_cycles,
            self.counters.stall_cycles,
            self.counters.useful_macs,
            self.counters.raw_macs,
            self.counters.weight_bytes_loaded,
        )
    }
}

/// Header for the deterministic report block.
pub const DETERMINISTIC_HEADER: &str =
    "Deterministic report (outputs, digest and simulated cycle counts; cases run twice):";
/// Header for the host timing block.
pub const TIMING_HEADER: &str =
    "Timing report (host-dependent wall clock; not part of determinism checks):";

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn values<P: Precision>(len: usize, seed: u64) -> Vec<P::Elem> {
    let mut state = seed | 1;
    let span = (P::MAX_VAL - P::MIN_VAL + 1) as u64;
    (0..len)
        .map(|_| {
            let offset = (xorshift(&mut state) % span) as i32;
            P::clamp(P::MIN_VAL + offset)
        })
        .collect()
}

fn naive_gemm<P: Precision>(
    a: &[P::Elem],
    b: &[P::Elem],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<i64> {
    let mut c = vec![0i64; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0i64;
            for ki in 0..k {
                acc += P::elem_to_i64(a[mi * k + ki]) * P::elem_to_i64(b[ki * n + ni]);
            }
            c[mi * n + ni] = acc;
        }
    }
    c
}

fn naive_conv<P: Precision>(
    img: &[P::Elem],
    kernel: &[P::Elem; 9],
    h: usize,
    w: usize,
) -> Vec<i64> {
    let out_h = h - 2;
    let out_w = w - 2;
    let mut out = vec![0i64; out_h * out_w];
    for y in 0..out_h {
        for x in 0..out_w {
            let mut acc = 0i64;
            for (tap, &weight) in kernel.iter().enumerate() {
                let image_row = y + tap / 3;
                let image_col = x + tap % 3;
                acc += P::elem_to_i64(img[image_row * w + image_col]) * P::elem_to_i64(weight);
            }
            out[y * out_w + x] = acc;
        }
    }
    out
}

fn digest(values: &[i64]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for value in values {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn run_gemm_once<const DIM: usize, P: Precision>(
    a: &[P::Elem],
    b: &[P::Elem],
    m: usize,
    n: usize,
    k: usize,
) -> (Vec<i64>, Counters) {
    let mut out = vec![P::ZERO_ACC; m * n];
    let mut npu = VirtualNpu::<DIM, P>::new();
    gemm_i8(&mut npu, a, b, &mut out, m, n, k);
    let converted = out.iter().map(|&value| P::acc_to_i64(value)).collect();
    (converted, npu.counters())
}

fn run_conv_once<const DIM: usize, P: Precision>(
    img: &[P::Elem],
    kernel: &[P::Elem; 9],
    h: usize,
    w: usize,
) -> (Vec<i64>, Counters) {
    let mut out = vec![P::ZERO_ACC; (h - 2) * (w - 2)];
    let mut npu = VirtualNpu::<DIM, P>::new();
    conv3x3(&mut npu, img, kernel, &mut out, h, w);
    let converted = out.iter().map(|&value| P::acc_to_i64(value)).collect();
    (converted, npu.counters())
}

fn check_outputs(context: &str, label: &str, got: &[i64], want: &[i64]) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!(
            "{context}: {label} length mismatch (got {}, expected {})",
            got.len(),
            want.len()
        ));
    }
    if let Some((index, (got, want))) = got.iter().zip(want).enumerate().find(|(_, (g, w))| g != w)
    {
        return Err(format!(
            "{context}: {label} mismatch at index {index}: got {got}, expected {want}"
        ));
    }
    Ok(())
}

fn deterministic_gemm<const DIM: usize, P: Precision>(
    case: &ProfileCase,
    m: usize,
    n: usize,
    k: usize,
) -> Result<RunReport, String> {
    let a = values::<P>(m * k, case.seed);
    let b = values::<P>(k * n, case.seed.wrapping_add(1));
    let expected = naive_gemm::<P>(&a, &b, m, n, k);
    let (first, first_counters) = run_gemm_once::<DIM, P>(&a, &b, m, n, k);
    let (second, second_counters) = run_gemm_once::<DIM, P>(&a, &b, m, n, k);
    let context = format!("case `{}`", case.name);
    check_outputs(&context, "simulator vs scalar reference", &first, &expected)?;
    check_outputs(&context, "run 2 vs run 1 output", &second, &first)?;
    if first_counters != second_counters {
        return Err(format!(
            "{context}: run 2 vs run 1 counters differ: {:?} vs {:?}",
            second_counters, first_counters
        ));
    }
    Ok(RunReport {
        name: case.name.clone(),
        dim: DIM,
        precision: case.precision,
        workload: case.workload,
        output_len: first.len(),
        output_digest: digest(&first),
        counters: first_counters,
        macs_per_cycle: VirtualNpu::<DIM, P>::MACS_PER_CYCLE,
        compute_cycles_per_tile: VirtualNpu::<DIM, P>::COMPUTE_CYCLES,
    })
}

fn deterministic_conv<const DIM: usize, P: Precision>(
    case: &ProfileCase,
    h: usize,
    w: usize,
) -> Result<RunReport, String> {
    let img = values::<P>(h * w, case.seed);
    let kernel_values = values::<P>(9, case.seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
    let kernel: [P::Elem; 9] = kernel_values
        .try_into()
        .map_err(|_| "failed to build 3x3 kernel".to_string())?;
    let expected = naive_conv::<P>(&img, &kernel, h, w);
    let (first, first_counters) = run_conv_once::<DIM, P>(&img, &kernel, h, w);
    let (second, second_counters) = run_conv_once::<DIM, P>(&img, &kernel, h, w);
    let context = format!("case `{}`", case.name);
    check_outputs(&context, "simulator vs scalar reference", &first, &expected)?;
    check_outputs(&context, "run 2 vs run 1 output", &second, &first)?;
    if first_counters != second_counters {
        return Err(format!(
            "{context}: run 2 vs run 1 counters differ: {:?} vs {:?}",
            second_counters, first_counters
        ));
    }
    Ok(RunReport {
        name: case.name.clone(),
        dim: DIM,
        precision: case.precision,
        workload: case.workload,
        output_len: first.len(),
        output_digest: digest(&first),
        counters: first_counters,
        macs_per_cycle: VirtualNpu::<DIM, P>::MACS_PER_CYCLE,
        compute_cycles_per_tile: VirtualNpu::<DIM, P>::COMPUTE_CYCLES,
    })
}

fn deterministic_case<const DIM: usize, P: Precision>(
    case: &ProfileCase,
) -> Result<RunReport, String> {
    match case.workload {
        WorkloadKind::Gemm { m, n, k } => deterministic_gemm::<DIM, P>(case, m, n, k),
        WorkloadKind::Conv { h, w } => deterministic_conv::<DIM, P>(case, h, w),
    }
}

macro_rules! dispatch_precision {
    ($precision:expr, $function:ident, $dim:tt, $($argument:expr),*) => {
        match $precision {
            PrecisionId::Int2 => $function::<$dim, Int2>($($argument),*),
            PrecisionId::Ternary => $function::<$dim, Ternary>($($argument),*),
            PrecisionId::Int4 => $function::<$dim, Int4>($($argument),*),
            PrecisionId::Int8 => $function::<$dim, Int8>($($argument),*),
            PrecisionId::Int16 => $function::<$dim, Int16>($($argument),*),
        }
    };
}

/// Execute one profile case twice and validate both runs against a scalar
/// reference and against each other.
pub fn run_deterministic(case: &ProfileCase) -> Result<RunReport, String> {
    if !SUPPORTED_DIMS.contains(&case.dim) {
        return Err(format!(
            "unsupported dim {} (supported: 4, 8, 16, 32, 64)",
            case.dim
        ));
    }
    match case.dim {
        4 => dispatch_precision!(case.precision, deterministic_case, 4, case),
        8 => dispatch_precision!(case.precision, deterministic_case, 8, case),
        16 => dispatch_precision!(case.precision, deterministic_case, 16, case),
        32 => dispatch_precision!(case.precision, deterministic_case, 32, case),
        64 => dispatch_precision!(case.precision, deterministic_case, 64, case),
        other => Err(format!(
            "unsupported dim {other} (supported: 4, 8, 16, 32, 64)"
        )),
    }
}

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn timed<T>(mut f: impl FnMut() -> T) -> Duration {
    let start = Instant::now();
    let value = f();
    let elapsed = start.elapsed();
    drop(black_box(value));
    elapsed
}

fn bench<T>(mut f: impl FnMut() -> T) -> Duration {
    for _ in 0..2 {
        drop(black_box(f()));
    }
    let mut samples = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        samples.push(timed(&mut f));
    }
    median(&mut samples)
}

fn time_gemm<const DIM: usize, P: Precision>(
    case: &ProfileCase,
    m: usize,
    n: usize,
    k: usize,
) -> (Duration, Duration) {
    let a = values::<P>(m * k, case.seed);
    let b = values::<P>(k * n, case.seed.wrapping_add(1));
    let host = bench(|| naive_gemm::<P>(black_box(&a), black_box(&b), m, n, k));
    let sim = bench(|| {
        let mut out = vec![P::ZERO_ACC; m * n];
        let mut npu = VirtualNpu::<DIM, P>::new();
        gemm_i8(&mut npu, black_box(&a), black_box(&b), &mut out, m, n, k);
        (npu.counters(), out)
    });
    (host, sim)
}

fn time_conv<const DIM: usize, P: Precision>(
    case: &ProfileCase,
    h: usize,
    w: usize,
) -> (Duration, Duration) {
    let img = values::<P>(h * w, case.seed);
    let kernel_values = values::<P>(9, case.seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
    let kernel: [P::Elem; 9] = kernel_values
        .try_into()
        .expect("9 generated kernel elements");
    let host = bench(|| naive_conv::<P>(black_box(&img), black_box(&kernel), h, w));
    let sim = bench(|| {
        let mut out = vec![P::ZERO_ACC; (h - 2) * (w - 2)];
        let mut npu = VirtualNpu::<DIM, P>::new();
        conv3x3(&mut npu, black_box(&img), &kernel, &mut out, h, w);
        (npu.counters(), out)
    });
    (host, sim)
}

fn time_case_generic<const DIM: usize, P: Precision>(
    case: &ProfileCase,
) -> Result<(Duration, Duration), String> {
    match case.workload {
        WorkloadKind::Gemm { m, n, k } => Ok(time_gemm::<DIM, P>(case, m, n, k)),
        WorkloadKind::Conv { h, w } => Ok(time_conv::<DIM, P>(case, h, w)),
    }
}

/// Time the host reference and simulator for one already-validated case.
pub fn time_case(case: &ProfileCase) -> Result<(Duration, Duration), String> {
    if !SUPPORTED_DIMS.contains(&case.dim) {
        return Err(format!(
            "unsupported dim {} (supported: 4, 8, 16, 32, 64)",
            case.dim
        ));
    }
    match case.dim {
        4 => dispatch_precision!(case.precision, time_case_generic, 4, case),
        8 => dispatch_precision!(case.precision, time_case_generic, 8, case),
        16 => dispatch_precision!(case.precision, time_case_generic, 16, case),
        32 => dispatch_precision!(case.precision, time_case_generic, 32, case),
        64 => dispatch_precision!(case.precision, time_case_generic, 64, case),
        other => Err(format!(
            "unsupported dim {other} (supported: 4, 8, 16, 32, 64)"
        )),
    }
}

/// Format one host timing row from a deterministic report.
pub fn timing_line(report: &RunReport, host: Duration, sim: Duration) -> String {
    let counters = &report.counters;
    let virtual_us = counters.total_cycles as f64 * CYCLE_NS / 1_000.0;
    let host_us = host.as_secs_f64() * 1e6;
    let sim_us = sim.as_secs_f64() * 1e6;
    let utilization = counters.useful_macs as f64
        / (counters.total_cycles * report.macs_per_cycle) as f64
        * 100.0;
    let compute_util = counters.useful_macs as f64
        / (counters.compute_cycles * report.macs_per_cycle) as f64
        * 100.0;
    let tiles = counters.compute_cycles / report.compute_cycles_per_tile;
    format!(
        "{:<28} {:>4} {:<8} {:<9} {:>6} {:>11} {:>11} {:>10} {:>10} {:>10} {:>8} {:>8}",
        report.name,
        report.dim,
        report.precision.name(),
        report.workload.shape(),
        tiles,
        counters.compute_cycles,
        counters.total_cycles,
        format!("{virtual_us:.3}"),
        format!("{host_us:.3}"),
        format!("{sim_us:.3}"),
        format!("{utilization:.2}"),
        format!("{compute_util:.2}"),
    )
}
