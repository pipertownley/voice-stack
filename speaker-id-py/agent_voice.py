#!/usr/bin/env python3
"""Synthesize agent voice samples via Voxtral TTS and save as WAV files."""

import io
import os

import soundfile as sf
from openai import OpenAI

BASE_URL = "http://192.168.1.118:8000"
OUT_DIR = os.path.join(os.path.dirname(__file__), "agent_samples")

PHRASES = [
    ("hello", "Hello! How can I help you today?"),
    ("yes", "Yes, I understand what you're saying."),
    ("thinking", "Let me think about that for a moment."),
    ("confirm", "I heard you correctly. Let me process that."),
    ("goodbye", "Goodbye! It was nice talking with you."),
]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key="none")

    for slug, text in PHRASES:
        path = os.path.join(OUT_DIR, f"{slug}.wav")
        print(f"synthesizing: {slug}...", end=" ", flush=True)

        resp = client.audio.speech.create(
            model="mistralai/Voxtral-4B-TTS-2603",
            voice="es_female",
            input=text,
            speed="1.0",
        )

        buf = io.BytesIO()
        for chunk in resp.iter_bytes():
            buf.write(chunk)

        buf.seek(0)
        data, sr = sf.read(buf, dtype="float32")

        if data.ndim == 2:
            data = data.mean(axis=1)

        sf.write(path, data, sr)
        print(f"done ({len(data) / sr:.1f}s, {sr}Hz)")


if __name__ == "__main__":
    main()
