import asyncio
import json
import struct
import sys
import wave

import websockets

AUDIO_PIPELINE_WS = "ws://localhost:3002/ws"
SAMPLE_RATE = 16000


def wav_to_pcm16(path: str) -> bytes:
    with wave.open(path, "rb") as w:
        nchannels = w.getnchannels()
        sampwidth = w.getsampwidth()
        framerate = w.getframerate()
        nframes = w.getnframes()
        raw = w.readframes(nframes)
    if framerate != 16000:
        raise ValueError(f"expected 16kHz, got {framerate}")
    if nchannels != 1:
        raise ValueError(f"expected mono, got {nchannels}")
    if sampwidth == 2:
        return raw
    if sampwidth == 1:
        return b"".join(struct.pack("<h", (b - 128) << 8) for b in raw)
    raise ValueError(f"unsupported sample width: {sampwidth}")


async def main():
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <wav-file> [sleep_secs]")
        sys.exit(1)

    wav_path = sys.argv[1]
    sleep_secs = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    pcm = wav_to_pcm16(wav_path)
    print(f"streaming {wav_path}: {len(pcm)} bytes PCM16 @ 16kHz (sleeping {sleep_secs}s)")

    async with websockets.connect(AUDIO_PIPELINE_WS) as ws:
        await ws.send(pcm)
        await asyncio.sleep(sleep_secs)

        transcripts = []
        while True:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=3.0)
                if isinstance(msg, str):
                    data = json.loads(msg)
                    if data.get("type"):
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
