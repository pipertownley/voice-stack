FROM rust:1.85-bookworm AS builder
WORKDIR /app

# Cache dependencies first.
COPY Cargo.toml .
COPY Cargo.lock .
COPY ai-memory/Cargo.toml ai-memory/Cargo.toml
COPY audio-pipeline/Cargo.toml audio-pipeline/Cargo.toml
COPY speaker-id/Cargo.toml speaker-id/Cargo.toml
RUN for crate in ai-memory audio-pipeline speaker-id; do \
      mkdir -p $crate/src && \
      echo 'fn main() {}' > $crate/src/main.rs && \
      touch $crate/src/lib.rs; \
    done
RUN cargo build --release -p ai-memory

# Build the real application.
COPY ai-memory/src ai-memory/src
RUN find ai-memory/src -type f -exec touch {} +
RUN cargo build --release -p ai-memory

FROM debian:bookworm-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /app/target/release/ai-memory /usr/local/bin/
EXPOSE 3000
CMD ["ai-memory"]
