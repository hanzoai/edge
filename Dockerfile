FROM rust:1.88-slim-bookworm AS builder
WORKDIR /app
COPY . .
RUN cargo build --release -p hanzo-edge

FROM debian:bookworm-slim
COPY --from=builder /app/target/release/hanzo-edge /usr/bin/hanzo-edge
ENTRYPOINT ["/usr/bin/hanzo-edge"]
