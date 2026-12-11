# ldlt-npu — common commands.

SHELL := /bin/sh
CARGO ?= cargo

.PHONY: help check test test-release lint fmt fmt-check clippy bench package clean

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

package:
	$(CARGO) package --list
	$(CARGO) package --allow-dirty

clean:
	$(CARGO) clean
