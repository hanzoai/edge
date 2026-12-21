HOST_PKGS := -p hanzo-edge-core -p hanzo-edge

.PHONY: build build-metal build-cuda build-wasm test clean check fmt lint

build:
	cargo build --release -p hanzo-edge

build-metal:
	cargo build --release -p hanzo-edge --features metal

build-cuda:
	cargo build --release -p hanzo-edge --features cuda

build-wasm:
	cargo build -p hanzo-edge-wasm --target wasm32-unknown-unknown --release
	wasm-bindgen target/wasm32-unknown-unknown/release/hanzo_edge_wasm.wasm --out-dir pkg --target web

test:
	cargo test $(HOST_PKGS)

check:
	cargo check $(HOST_PKGS)

fmt:
	cargo fmt --all

lint:
	cargo clippy $(HOST_PKGS) -- -D warnings

clean:
	cargo clean
	rm -rf pkg/
