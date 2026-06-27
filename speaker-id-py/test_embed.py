#!/usr/bin/env python3
"""Test embedding quality: cosine similarity for same-speaker vs different-speaker pairs."""

import argparse
import glob
import os
import random

import soundfile as sf
import torch
from model import SpeakerEmbeddingCNN, mel_spectrogram

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def files_by_speaker(root):
    files = sorted(glob.glob(os.path.join(root, "*", "*", "*.flac")))
    by_spk = {}
    for f in files:
        spk = os.path.basename(os.path.dirname(os.path.dirname(f)))
        by_spk.setdefault(spk, []).append(f)
    return by_spk


def embed_file(model, path):
    wav, sr = sf.read(path, dtype="float32")
    wav = torch.from_numpy(wav).to(device)
    mel = mel_spectrogram(wav, sr).unsqueeze(0).to(device)
    emb = model.forward_embedding(mel)
    return emb.squeeze(0).cpu()


def cosine(a, b):
    return (a @ b).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="path to LibriSpeech train-clean-100 root")
    parser.add_argument("--model", default="model/speakerCNN_arcface.plt")
    parser.add_argument("--embedding-dim", type=int, default=128, help="embedding dimension of model checkpoint")
    parser.add_argument("--pairs", type=int, default=200)
    args = parser.parse_args()

    model = SpeakerEmbeddingCNN(embedding_dim=args.embedding_dim).to(device).eval()
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
    print(f"model loaded from {args.model}")

    by_spk = files_by_speaker(args.data)
    speakers = list(by_spk.keys())
    print(f"speakers: {len(speakers)}")

    same_sims = []
    diff_sims = []

    for _ in range(args.pairs):
        spk = random.choice(speakers)
        a, b = random.sample(by_spk[spk], 2)
        ea, eb = embed_file(model, a), embed_file(model, b)
        same_sims.append(cosine(ea, eb))

    for _ in range(args.pairs):
        sa, sb = random.sample(speakers, 2)
        a = random.choice(by_spk[sa])
        b = random.choice(by_spk[sb])
        ea, eb = embed_file(model, a), embed_file(model, b)
        diff_sims.append(cosine(ea, eb))

    same_t = torch.tensor(same_sims)
    diff_t = torch.tensor(diff_sims)

    print(f"\nsame-speaker cosine sim:")
    print(f"  mean={same_t.mean():.4f}  median={same_t.median():.4f}  "
          f"min={same_t.min():.4f}  max={same_t.max():.4f}")
    print(f"different-speaker cosine sim:")
    print(f"  mean={diff_t.mean():.4f}  median={diff_t.median():.4f}  "
          f"min={diff_t.min():.4f}  max={diff_t.max():.4f}")
    print(f"  fraction > 0.5: {(diff_t > 0.5).sum().item() / len(diff_t):.2%}")

    thr = 0.0
    best_eer = float("inf")
    for t in [i / 100 for i in range(-100, 100)]:
        far = (diff_t > t).sum().item() / len(diff_t)
        frr = (same_t <= t).sum().item() / len(same_t)
        eer = (far + frr) / 2
        if eer < best_eer:
            best_eer = eer
            thr = t
    print(f"EER threshold={thr:.2f}  EER={best_eer:.2%}")


if __name__ == "__main__":
    main()
