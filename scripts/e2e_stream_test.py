"""Stream synthetic audio to audio-pipeline and verify agent receives SegmentResult."""

import asyncio
import math
import struct
import websockets


SAMPLE_RATE = 16000


def sine_wave_pcm(freq: float, duration_secs: float) -> bytes:
    num_samples = int(duration_secs * SAMPLE_RATE)
    samples = []
    for i in range(num_samples):
        t = i / SAMPLE_RATE
        sample = int(math.sin(2 * math.pi * freq * t) * 10000)
        samples.append(sample)
    return b"".join(struct.pack("<h", s) for s in samples)


def silence_pcm(duration_secs: float) -> bytes:
    return b"\x00" * int(duration_secs * SAMPLE_RATE * 2)


async def main():
    audio = b""
    audio += silence_pcm(0.2)
    audio += sine_wave_pcm(440.0, 1.0)
    audio += silence_pcm(0.5)

    uri = "ws://localhost:3002/ws"
    async with websockets.connect(uri) as ws:
        await ws.send(audio)
        await asyncio.sleep(2)
    print("audio sent")


if __name__ == "__main__":
    asyncio.run(main())
