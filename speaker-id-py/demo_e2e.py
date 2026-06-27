#!/usr/bin/env python3
"""End-to-end demo: enroll speakers, then match."""

import soundfile as sf
import torch
from model import SpeakerEmbeddingCNN, mel_spectrogram

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = SpeakerEmbeddingCNN(embedding_dim=256).to(device).eval()
state = torch.load("model/speakerCNN_scratch.plt", map_location="cpu", weights_only=True)
if "model" in state:
    state = state["model"]
model.load_state_dict(state, strict=False)


def embed_file(path):
    wav, sr = sf.read(path, dtype="float32")
    wav = torch.from_numpy(wav).to(device)
    mel = mel_spectrogram(wav, sr).unsqueeze(0).to(device)
    return model.forward_embedding(mel).squeeze(0).cpu()


# Register some speakers
print("=== ENROLL ===")
enrolled = {
    "piper": embed_file("test1.wav"),
    "test2": embed_file("test2.wav"),
    "test3": embed_file("test3.wav"),
}
for name in enrolled:
    print(f"  {name}: enrolled ({enrolled[name].shape[0]}-dim)")

# Match a new utterance
print("\n=== MATCH ===")
for f in ["test1.wav", "test2.wav", "test3.wav"]:
    emb = embed_file(f)
    scores = {name: (emb @ enrolled[name]).item() for name in enrolled}
    best = max(scores, key=scores.get)
    print(f"  {f}: best match = {best} (cosine={scores[best]:.4f})")
    if scores[best] < 0.5:
        print("    -> UNKNOWN (below threshold)")
