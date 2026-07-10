FROM rust:1.85-bookworm AS builder
WORKDIR /app

# Cache dependencies first.
COPY Cargo.toml .
COPY Cargo.lock .
COPY ai-memory/Cargo.toml ai-memory/Cargo.toml
COPY audio-pipeline/Cargo.toml audio-pipeline/Cargo.toml
RUN for crate in ai-memory audio-pipeline; do \
      mkdir -p $crate/src && \
      echo 'fn main() {}' > $crate/src/main.rs && \
      touch $crate/src/lib.rs; \
    done
RUN cargo build --release -p audio-pipeline

# Build the real application.
COPY audio-pipeline/src audio-pipeline/src
COPY audio-pipeline/config.toml audio-pipeline/config.toml
RUN curl -L -f -o audio-pipeline/silero_vad.onnx \
      https://huggingface.co/runanywhere/silero-vad-v5/resolve/main/silero_vad.onnx \
    && test -s audio-pipeline/silero_vad.onnx \
    && test "$(stat -c %s audio-pipeline/silero_vad.onnx)" -gt 1000000
RUN find audio-pipeline/src -type f -exec touch {} +
RUN cargo build --release -p audio-pipeline

FROM debian:bookworm-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /app/target/release/audio-pipeline /usr/local/bin/
COPY --from=builder /app/audio-pipeline/config.toml ./config.toml
COPY --from=builder /app/audio-pipeline/silero_vad.onnx ./silero_vad.onnx
EXPOSE 3002
CMD ["audio-pipeline"]
