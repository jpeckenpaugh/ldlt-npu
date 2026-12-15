# Tested development container for ldlt-npu.
# Pinned Rust toolchain with rustfmt, clippy, and the wasm32 target.
FROM rust:1.88.0-bookworm

RUN rustup component add rustfmt clippy \
    && rustup target add wasm32-unknown-unknown

WORKDIR /work

COPY . .

# Default check: formatting, lints, tests, wasm build, and profile determinism.
CMD ["sh", "-c", "cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test && cargo build --target wasm32-unknown-unknown"]
