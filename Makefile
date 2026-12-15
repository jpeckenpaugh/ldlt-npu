# ldlt-npu — common commands.

SHELL := /bin/sh
CARGO ?= cargo

.PHONY: help check test test-release lint fmt fmt-check clippy bench bench-profile container-test package clean

help:
	@printf '%s\n' \
	  'ldlt-npu targets:' \
	  '  make check        test + lint' \
	  '  make test         debug tests' \
	  '  make test-release optimized tests' \
	  '  make lint         fmt check + clippy -D warnings' \
	  '  make fmt          format sources' \
	  '  make fmt-check    verify formatting' \
	  '  make clippy       clippy with warnings denied' \
	  '  make bench        all four benchmark harnesses' \
	  '  make bench-profile deterministic profile report (standard.profile)' \
	  '  make container-test build dev container and run checks inside' \
	  '  make package      package list + package verification' \
	  '  make clean        remove build artifacts'

check: test lint

test:
	$(CARGO) test

test-release:
	$(CARGO) test --release

lint: fmt-check clippy

fmt:
	$(CARGO) fmt

fmt-check:
	$(CARGO) fmt --check

clippy:
	$(CARGO) clippy --all-targets -- -D warnings

bench:
	$(CARGO) bench --bench workloads
	$(CARGO) bench --bench streaming
	$(CARGO) bench --bench shadow
	$(CARGO) bench --bench mesh

bench-profile:
	$(CARGO) bench --bench workloads -- --profile benches/profiles/standard.profile --deterministic-only

container-test:
	docker build -t ldlt-npu-dev .
	docker run --rm ldlt-npu-dev sh -c 'cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test && cargo build --target wasm32-unknown-unknown'

package:
	$(CARGO) package --list
	$(CARGO) package

clean:
	$(CARGO) clean
