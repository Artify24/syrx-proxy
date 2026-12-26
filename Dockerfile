# Build stage
FROM rust:1.85-slim AS builder
WORKDIR /app

COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src && echo "fn main() {}" > src/main.rs
RUN cargo build --release && rm -rf src

COPY src ./src
RUN touch src/main.rs && cargo build --release

# Runtime stage
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/aegis-proxy /usr/local/bin/aegis-proxy

ENV AEGIS_HOST=0.0.0.0
ENV AEGIS_PORT=8787
EXPOSE 8787

CMD ["aegis-proxy"]
