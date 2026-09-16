#!/usr/bin/env bash
# Test Qwen3-TTS 1.7B Base voice cloning — Spanish reference → English output.
# Also supports uploading, listing, and deleting persistent voices.
#
# Usage:
#   ./test_qwen_voice_clone.sh [--ref-wav FILE] [--ref-text FILE] [--prompt TEXT] [--output FILE]
#   ./test_qwen_voice_clone.sh --upload NAME [--ref-wav FILE] [--ref-text FILE] [--prompt TEXT] [--output FILE]
#   ./test_qwen_voice_clone.sh --test-voice NAME
#   ./test_qwen_voice_clone.sh --list
#   ./test_qwen_voice_clone.sh --delete NAME
#
# After --upload, set TTS_VOICE=NAME in audio pipeline env/docker-compose.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# ── Defaults ───────────────────────────────────────────────────────────

REF_WAV="${PROJECT_ROOT}/voices/spanish-voice-sample-01-s150-166.wav"
REF_TXT="${PROJECT_ROOT}/voices/spanish-voice-sample-01-s150-166.txt"
OUT_WAV="${PROJECT_ROOT}/voices/qwen_cloned_output.wav"

QWEN_TTS_URL="${QWEN_TTS_URL:-http://riptide.local:8000}"
MODEL="Qwen/Qwen3-TTS-12Hz-1.7B-Base"

ENGLISH_PROMPT="Hello! This is a test of the Qwen3-TTS voice cloning system. The original speaker was speaking Spanish — specifically, she said: ¡Uf! Sí, para bueno, es fin de semana. But now I am speaking English with that same voice, and it sounds pretty natural. ¿Cómo es posible? Well, the model learned the speaker's timbre, rhythm, and prosody from just a few seconds of reference audio, so it can generate speech in any language while preserving the vocal identity. Muy interesante, ¿no? Thank you for listening."

# ── Helpers ────────────────────────────────────────────────────────────

now_ms() { python3 -c 'import time; print(int(time.time() * 1000))'; }

speech_request() {
  local json_file="$1" out_file="$2" label="$3"
  local start_ms
  start_ms="$(now_ms)"
  curl -sS -X POST "${QWEN_TTS_URL}/v1/audio/speech" \
    -H 'Content-Type: application/json' \
    -d "@${json_file}" --output "$out_file"
  local end_ms="$(now_ms)"
  local elapsed=$((end_ms - start_ms))
  local size
  size="$(wc -c < "$out_file" | tr -d ' ')"
  echo "  ${label}: ${elapsed}ms, ${size} bytes → ${out_file}"
}

# ── CLI ────────────────────────────────────────────────────────────────

UPLOAD=false
LIST=false
DELETE=false
TEST_VOICE=false
VOICE_NAME=""

usage() {
  cat <<EOF
Usage: $0 [flags]

Test mode (default, inline ref_audio):
  $0 [--ref-wav FILE] [--ref-text FILE] [--prompt TEXT] [--output FILE]

Upload + test (upload → cached):
  $0 --upload NAME [--ref-wav FILE] [--ref-text FILE] [--prompt TEXT] [--output FILE]

Test uploaded voice:
  $0 --test-voice NAME [--output FILE]

Other:
  $0 --list
  $0 --delete NAME

Flags:
  --ref-wav FILE    Reference audio (default: spanish-voice-sample-01-s150-166.wav)
  --ref-text FILE   Reference transcript (default: derived from ref-wav name)
  --output FILE     Output WAV path (default: qwen_cloned_output.wav)
  --prompt TEXT     Text to synthesize (default: English/Spanish mixed prompt)
  --upload NAME     Register voice as NAME, then test cached
  --test-voice NAME Test against already-uploaded voice NAME
  --list            List uploaded voices on server
  --delete NAME     Remove an uploaded voice
EOF
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prompt)     ENGLISH_PROMPT="$2"; shift 2 ;;
    --ref-text)   REF_TXT="$2"; shift 2 ;;
    --output)     OUT_WAV="$2"; shift 2 ;;
    --ref-wav)    REF_WAV="$2"; shift 2 ;;
    --upload)     UPLOAD=true; VOICE_NAME="$2"; shift 2 ;;
    --test-voice) TEST_VOICE=true; VOICE_NAME="$2"; shift 2 ;;
    --list)       LIST=true; shift ;;
    --delete)     DELETE=true; VOICE_NAME="$2"; shift 2 ;;
    -h|--help)    usage ;;
    *) usage ;;
  esac
done

# ── List ───────────────────────────────────────────────────────────────

if $LIST; then
  curl -sS "${QWEN_TTS_URL}/v1/audio/voices" | python3 -m json.tool
  exit 0
fi

# ── Delete ─────────────────────────────────────────────────────────────

if $DELETE; then
  echo "Deleting voice '${VOICE_NAME}'..."
  curl -sS -X DELETE "${QWEN_TTS_URL}/v1/audio/voices/${VOICE_NAME}"
  echo ""
  exit 0
fi

# ── Test uploaded voice only ───────────────────────────────────────────

if $TEST_VOICE; then
  JSON_BODY="$(mktemp)"
  trap 'rm -f "$JSON_BODY"' EXIT

  cat > "$JSON_BODY" <<EOF
{
  "model": "$MODEL",
  "input": "$ENGLISH_PROMPT",
  "voice": "$VOICE_NAME",
  "task_type": "Base",
  "language": "English",
  "response_format": "wav"
}
EOF

  echo "Testing uploaded voice '${VOICE_NAME}'..."
  echo "Server: $QWEN_TTS_URL"
  echo ""
  speech_request "$JSON_BODY" "$OUT_WAV" "cached"
  exit 0
fi

# ── Validate input files ───────────────────────────────────────────────

for f in "$REF_WAV" "$REF_TXT"; do
  if [ ! -f "$f" ]; then
    echo "Missing: $f" >&2
    exit 1
  fi
done

REF_TEXT="$(<"$REF_TXT")"

if $UPLOAD && [ -z "$VOICE_NAME" ]; then
  echo "Error: --upload requires a voice name" >&2
  usage
fi

# ── Build JSON payloads ────────────────────────────────────────────────

REF_AUDIO_B64="data:audio/wav;base64,$(base64 -i "$REF_WAV")"

INLINE_JSON="$(mktemp)"
CACHED_JSON="$(mktemp)"
trap 'rm -f "$INLINE_JSON" "$CACHED_JSON"' EXIT

cat > "$INLINE_JSON" <<EOF
{
  "model": "$MODEL",
  "input": "$ENGLISH_PROMPT",
  "task_type": "Base",
  "language": "English",
  "ref_audio": "$REF_AUDIO_B64",
  "ref_text": "$REF_TEXT",
  "response_format": "wav"
}
EOF

cat > "$CACHED_JSON" <<EOF
{
  "model": "$MODEL",
  "input": "$ENGLISH_PROMPT",
  "voice": "$VOICE_NAME",
  "task_type": "Base",
  "language": "English",
  "response_format": "wav"
}
EOF

# ── Run ────────────────────────────────────────────────────────────────

echo "Ref audio:      ${REF_WAV##*/}"
echo "Ref text:       ${REF_TEXT:0:80}..."
echo "Prompt:         $ENGLISH_PROMPT"
echo "Server:         $QWEN_TTS_URL"
echo ""

# 1. Inline ref_audio test → $OUT_WAV (test-only mode)
if $UPLOAD; then
  echo "(skipping inline test — uploading directly)"
else
  speech_request "$INLINE_JSON" "$OUT_WAV" "inline"
fi

# 2. Upload + cached test
if $UPLOAD; then
  echo ""
  echo "Registering voice '${VOICE_NAME}'..."
  curl -sS -X POST "${QWEN_TTS_URL}/v1/audio/voices" \
    -F "audio_sample=@${REF_WAV}" \
    -F "name=${VOICE_NAME}" \
    -F "consent=test" \
    -F "ref_text=${REF_TEXT}"
  echo ""

  CACHED_OUT="$OUT_WAV"
  speech_request "$CACHED_JSON" "$CACHED_OUT" "cached"

  echo ""
  echo "Voice '${VOICE_NAME}' registered."
  echo "Add to audio pipeline:  TTS_VOICE=${VOICE_NAME}"
fi
