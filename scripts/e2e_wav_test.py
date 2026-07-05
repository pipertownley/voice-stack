"""Stream a WAV file to audio-pipeline and verify agent receives SegmentResult.

Usage:
    .venv/bin/python scripts/e2e_wav_test.py /Users/piper/Development/diarize/test1.wav
"""

import asyncio
import json
import struct
import sys
import wave

import websockets

AUDIO_PIPELINE_WS = "ws://localhost:3002/ws"


def wav_to_pcm16(path: str) -> bytes:
    with wave.open(path, "rb") as w:
        nchannels = w.getnchannels()
        sampwidth = w.getsampwidth()
        framerate = w.getframerate()
        nframes = w.getnframes()
        raw = w.readframes(nframes)

    if framerate != 16000:
        raise ValueError(f"expected 16kHz sample rate, got {framerate}")
    if nchannels != 1:
        raise ValueError(f"expected mono audio, got {nchannels} channels")

    if sampwidth == 2:
        # Already signed 16-bit little-endian PCM.
        return raw
    if sampwidth == 1:
        # Convert unsigned 8-bit PCM to signed 16-bit PCM.
        samples = [(b - 128) << 8 for b in raw]
        return b"".join(struct.pack("<h", s) for s in samples)

    raise ValueError(f"unsupported sample width: {sampwidth}")


async def main():
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <wav-file> [sleep_secs]")
        sys.exit(1)

    wav_path = sys.argv[1]
    sleep_secs = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    pcm = wav_to_pcm16(wav_path)
    duration_secs = len(pcm) / 32000  # 32KB/s = 16kHz * 2 bytes per sample
    print(f"streaming {wav_path}: {len(pcm)} bytes PCM16 @ 16kHz (~{duration_secs:.0f}s audio, sleeping {sleep_secs}s)")

    async with websockets.connect(AUDIO_PIPELINE_WS) as ws:
        await ws.send(pcm)
        await asyncio.sleep(sleep_secs)

        transcripts = []
        while True:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=3.0)
                if isinstance(msg, str):
                    data = json.loads(msg)
                    if data.get("type"):  # skip control messages
                        continue
                    if data.get("speaker_label") and data.get("text"):
                        transcripts.append(data["text"])
                        print(f"transcript: {data['speaker_label']}: {data['text']}")
            except asyncio.TimeoutError:
                break

        if transcripts:
            print(f"OK: received {len(transcripts)} transcripts")
        else:
            print("WARN: no transcripts received")
    print("done")


if __name__ == "__main__":
    asyncio.run(main())
