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
src/        simulator core
tests/      bit-exact, scaling, streaming, shadow, and mesh suites
benches/    four manual benchmark harnesses
examples/   small public-API examples
docs/       architecture notes
```

## Test and benchmark

```sh
cargo test
cargo test --release
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo build --target wasm32-unknown-unknown

cargo bench --bench workloads
cargo bench --bench streaming
cargo bench --bench shadow
cargo bench --bench mesh
```

Or:

```sh
make check
make bench
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Changelog](CHANGELOG.md)
- [Showcase](https://lodolite.livive.net/)

## License

MIT — see [LICENSE](LICENSE).
