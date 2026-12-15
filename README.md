# ldlt-npu

A deterministic, zero-allocation `#![no_std]` Rust simulator of a
weight-stationary systolic NPU.

This is the reusable simulator core extracted from the Lodolite project. The
browser demo, Tiny 2.1 benchmark, reports, and showcase assets live in
[`lodolite-livive-net`](https://github.com/jpeckenpaugh/lodolite-livive-net).

## What it is

- **Cycle-accurate.** Every clock edge is a deterministic state transition.
- **Inspectable.** Read every MAC, wavefront, partial sum, and counter.
- **`no_std`, zero allocation, zero dependencies.** No heap, no OS, no runtime.
- **`#![forbid(unsafe_code)]`.**
- **Scalable.** Array edges 4, 8, 16, 32, 64; INT2, Ternary, INT4, INT8, INT16.
- **Multiple dataflows.** Tiled, M-streaming, shadowed-weight, and mesh.
- **Verified.** Bit-exact, scaling, streaming, shadow, and mesh suites.

The default instance is a 16 × 16 INT8 array at 500 MHz:

```text
256 MACs/cycle · 0.256 TOPS · 16-cycle weight load · 47 compute ticks
```

## Install

Once published:

```toml
[dependencies]
ldlt-npu = "0.1"
```

The library name is `ldlt_npu`.

## Quick start

```rust
use ldlt_npu::{gemm_i8, Int8, VirtualNpu};

let mut npu = VirtualNpu::<16, Int8>::new();

let a = [1i8; 16 * 16];
let b = [1i8; 16 * 16];
let mut c = [0i32; 16 * 16];

gemm_i8(&mut npu, &a, &b, &mut c, 16, 16, 16);

assert_eq!(c[0], 16);
assert_eq!(npu.counters().useful_macs, 4096);
```

Run the examples:

```sh
cargo run --example quickstart
cargo run --example wavefront
```

## Workspace layout

```text
src/                 simulator core (no_std, zero dependencies)
tests/               bit-exact, scaling, streaming, shadow, mesh, and profile suites
benches/             four manual benchmark harnesses
benches/common/      host-side profile parser and generic reference helpers
benches/profiles/    checked-in workload profiles
examples/            small public-API examples
docs/                architecture notes
Dockerfile           pinned development container with Rust + wasm32 target
```

## Test and benchmark

```sh
cargo test
cargo test --release
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo build --target wasm32-unknown-unknown

cargo bench --bench workloads -- --profile benches/profiles/standard.profile
cargo bench --bench workloads -- --profile benches/profiles/standard.profile --deterministic-only
cargo bench --bench streaming
cargo bench --bench shadow
cargo bench --bench mesh
```

Or:

```sh
make check
make bench
make bench-profile
make container-test
```

### Benchmark profiles

`cargo bench --bench workloads` is driven by a checked-in profile
(`benches/profiles/standard.profile` by default, or `--profile <path>`). Each
case selects a supported array edge length (`4, 8, 16, 32, 64`), a precision
(`int2, ternary, int4, int8, int16`), a deterministic operand seed, and either
a GEMM shape (`m, n, k`) or valid 3x3 convolution shape (`h, w`). The standard
profile covers two array sizes (`8`, `16`) and two precisions (`int8`, `int16`)
in a 2x2 GEMM matrix plus two convolution cases.

Profile parsing lives in host bench code (`benches/common/`), not in the
`#![no_std]` library, and uses no external dependencies. Unknown keys, missing
fields, unsupported sizes, unsupported precisions, and malformed shapes fail
with a clear error and a nonzero exit status.

Every case is executed twice. Both simulator runs must match each other and a
generic scalar reference (using the precision's accumulator width, including
`i64` for `int16`) before any timing is printed. The deterministic report lists
the output length, an FNV-1a digest of all output values, and simulated cycle
counters; `--deterministic-only` suppresses the separate host-timing table so
two invocations can be diffed directly:

```sh
cargo bench --bench workloads -- --profile benches/profiles/standard.profile --deterministic-only > /tmp/run1.txt
cargo bench --bench workloads -- --profile benches/profiles/standard.profile --deterministic-only > /tmp/run2.txt
diff -u /tmp/run1.txt /tmp/run2.txt
```

Simulated cycle counts and outputs are deterministic. Host wall-clock columns
(`Host Ref us`, `Sim us`) are timing observations and are expected to vary.

### Development container

The repository includes a pinned Rust development container with `rustfmt`,
`clippy`, and the `wasm32-unknown-unknown` target:

```sh
docker build -t ldlt-npu-dev .
docker run --rm ldlt-npu-dev
```

The default container command runs formatting, clippy, tests, and the wasm
build. CI builds the container and runs the tests, wasm build, and profile
determinism checks inside it. The container only exercises host-side tooling;
the library contract remains unconditional `#![no_std]`,
`#![forbid(unsafe_code)]`, zero dependencies, and zero heap allocation.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Changelog](CHANGELOG.md)
- [Showcase](https://lodolite.livive.net/)

## License

MIT — see [LICENSE](LICENSE).
