# Hanzo Edge

On-device GGUF inference runtime (Rust workspace): library (`hanzo-edge-core`), CLI (`hanzo-edge`), and browser WASM module (`hanzo-edge-wasm`). Zero mandatory environment variables.

## Build & Test
```bash
make build       # cargo build --release -p hanzo-edge
make test        # cargo test -p hanzo-edge-core -p hanzo-edge
make check       # cargo check -p hanzo-edge-core -p hanzo-edge
make lint        # cargo clippy -p hanzo-edge-core -p hanzo-edge -- -D warnings
make fmt         # cargo fmt --all
make build-wasm  # wasm32-unknown-unknown build + wasm-bindgen -> pkg/
```

Host targets scope to `-p hanzo-edge-core -p hanzo-edge` because `edge-wasm` selects `tokenizers/unstable_wasm` instead of `onig`. `.cargo/config.toml` enables `+fp16` on `aarch64-unknown-linux-*` so `gemm-f16` assembles cleanly on LLVM 21+ / Rust 1.98+.

## Layout
- `edge-core/` — inference runtime (`Model`, GGUF loading, sessions, sampling, tokenizer)
- `edge-cli/` — `hanzo-edge` binary (`run`, `info`, `bench`, `serve` on `127.0.0.1:8080` by default)
- `edge-wasm/` — `wasm-bindgen` wrapper around `candle` + `tokenizers`
- `hanzo.yml` — canonical CI test/lint/fmt gate (`.hanzo/workflows/cicd.yml`)
- `docs/` — static site synced to `edge.hanzo.ai` via `.hanzo/workflows/site.yml`
