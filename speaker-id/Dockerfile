FROM rust:1.85-bookworm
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
RUN cargo build --release -p speaker-id

# Build the real application.
COPY speaker-id/src speaker-id/src
COPY speaker-id/speaker_cnn.pt speaker-id/
COPY speaker-id/mel_fbank.bin speaker-id/
RUN find speaker-id/src -type f -exec touch {} +
RUN cargo build --release -p speaker-id

# Reduce image size by removing the build tree while keeping the binary.
RUN cp /app/target/release/speaker-id /usr/local/bin/speaker-id && rm -rf /app/target

EXPOSE 3001
ENV MODEL_PATH=/app/speaker-id/speaker_cnn.pt
ENV MEL_FILTERBANK_PATH=/app/speaker-id/mel_fbank.bin
WORKDIR /app/speaker-id
CMD ["speaker-id"]
