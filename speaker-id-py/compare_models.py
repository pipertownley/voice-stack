#!/usr/bin/env python3
"""Compare embedding quality across models: original pretrained, scratch 256-dim, and optional SpeechBrain."""

import argparse
import glob
import os
import random
import sys

import soundfile as sf
import torch
import torch.nn.functional as F

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def files_by_speaker(root):
    files = sorted(glob.glob(os.path.join(root, "*", "*", "*.flac")))
    by_spk = {}
    for f in files:
        spk = os.path.basename(os.path.dirname(os.path.dirname(f)))
        by_spk.setdefault(spk, []).append(f)
    return by_spk


def make_pairs(by_spk, n=200, seed=42):
    rng = random.Random(seed)
    speakers = list(by_spk.keys())
    same, diff = [], []
    for _ in range(n):
        spk = rng.choice(speakers)
        a, b = rng.sample(by_spk[spk], 2)
        same.append((a, b))
    for _ in range(n):
        sa, sb = rng.sample(speakers, 2)
        diff.append((rng.choice(by_spk[sa]), rng.choice(by_spk[sb])))
    return same, diff


def cosine(a, b):
    return (a @ b).item()


def eval_model(name, embed_fn, same_pairs, diff_pairs):
    same_sims = [cosine(embed_fn(a), embed_fn(b)) for a, b in same_pairs]
    diff_sims = [cosine(embed_fn(a), embed_fn(b)) for a, b in diff_pairs]
    same_t = torch.tensor(same_sims)
    diff_t = torch.tensor(diff_sims)

    thr, best_eer = 0.0, float("inf")
    for t in [i / 100 for i in range(-100, 100)]:
        far = (diff_t > t).sum().item() / len(diff_t)
        frr = (same_t <= t).sum().item() / len(same_t)
        eer = (far + frr) / 2
        if eer < best_eer:
            best_eer, thr = eer, t

    return {
        "name": name,
        "same_mean": same_t.mean().item(),
        "same_median": same_t.median().item(),
        "same_min": same_t.min().item(),
        "diff_mean": diff_t.mean().item(),
        "diff_median": diff_t.median().item(),
        "diff_min": diff_t.min().item(),
        "eer": best_eer,
        "eer_thr": thr,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--pairs", type=int, default=500)
    parser.add_argument("--no-speechbrain", action="store_true")
    args = parser.parse_args()

    by_spk = files_by_speaker(args.data)
    same_pairs, diff_pairs = make_pairs(by_spk, args.pairs)
    results = []

    # --- Original 128-dim pretrained ---
    print("loading original 128-dim pretrained...")
    from model import SpeakerEmbeddingCNN as OrigCNN, mel_spectrogram as mel_fn
    orig_model = OrigCNN(embedding_dim=128).to(device).eval()
    state = torch.load("model/speakerCNN.plt", map_location="cpu", weights_only=True)
    orig_model.load_state_dict(state, strict=False)

    def orig_embed(path):
        wav, sr = sf.read(path, dtype="float32")
        wav = torch.from_numpy(wav).to(device)
        mel = mel_fn(wav, sr).unsqueeze(0).to(device)
        return orig_model.forward_embedding(mel).squeeze(0).cpu()
    results.append(eval_model("pretrained-128", orig_embed, same_pairs, diff_pairs))
    del orig_model

    # --- Scratch 256-dim ---
    scratch_path = "model/speakerCNN_scratch.plt"
    if os.path.exists(scratch_path):
        print("loading scratch 256-dim...")
        scratch_model = OrigCNN(embedding_dim=256).to(device).eval()
        state = torch.load(scratch_path, map_location="cpu", weights_only=True)
        if "model" in state:
            scratch_model.load_state_dict(state["model"])
        else:
            scratch_model.load_state_dict(state, strict=False)

        def scratch_embed(path):
            wav, sr = sf.read(path, dtype="float32")
            wav = torch.from_numpy(wav).to(device)
            mel = mel_fn(wav, sr).unsqueeze(0).to(device)
            return scratch_model.forward_embedding(mel).squeeze(0).cpu()
        results.append(eval_model("scratch-256", scratch_embed, same_pairs, diff_pairs))
        del scratch_model

    # --- SpeechBrain ECAPA-TDNN ---
    if not args.no_speechbrain:
        try:
            from speechbrain.inference.speaker import SpeakerRecognition
            import speechbrain.inference.interfaces as sb_interfaces
            if not hasattr(sb_interfaces.Pretrained, "device_type"):
                sb_interfaces.Pretrained.device_type = "cpu"
            print("loading SpeechBrain ECAPA-TDNN...")
            sb_model = SpeakerRecognition.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="model/speechbrain_ecapa",
                run_opts={"device": str(device)},
            )

            def sb_embed(path):
                wav, sr = sf.read(path, dtype="float32")
                wav = torch.from_numpy(wav).to(device)
                emb = sb_model.encode_batch(wav.unsqueeze(0))
                return F.normalize(emb.squeeze(0), p=2, dim=0).cpu()
            results.append(eval_model("speechbrain-ecapa", sb_embed, same_pairs, diff_pairs))
        except Exception as e:
            print(f"SpeechBrain failed MPS ({e}), trying CPU...", file=sys.stderr)
            try:
                sb_model = SpeakerRecognition.from_hparams(
                    source="speechbrain/spkrec-ecapa-voxceleb",
                    savedir="model/speechbrain_ecapa",
                    run_opts={"device": "cpu"},
                )

                def sb_embed(path):
                    wav, sr = sf.read(path, dtype="float32")
                    wav = torch.from_numpy(wav).to("cpu")
                    emb = sb_model.encode_batch(wav.unsqueeze(0))
                    return F.normalize(emb.squeeze(0), p=2, dim=0).cpu()
                results.append(eval_model("speechbrain-ecapa-cpu", sb_embed, same_pairs, diff_pairs))
            except Exception as e2:
                print(f"SpeechBrain not available ({e2}), skipping", file=sys.stderr)

    # --- WeSpeaker ResNet34 ---
    try:
        import torchaudio
        if not hasattr(torchaudio, "set_audio_backend"):
            torchaudio.set_audio_backend = lambda _: None
        import wespeaker
        print("loading WeSpeaker ResNet34 (VoxCeleb)...")
        ws_model = wespeaker.load_model("voxceleb_resnet34")

        def ws_embed(path):
            emb = ws_model.extract_embedding(path)
            return torch.tensor(emb)
        results.append(eval_model("wespeaker-resnet34", ws_embed, same_pairs, diff_pairs))
        del ws_model
    except Exception as e:
        print(f"WeSpeaker not available ({e}), skipping", file=sys.stderr)

    # --- Results table ---
    print()
    print(f"{'Model':<22} {'Same-mean':>9} {'Same-med':>9} {'Diff-mean':>9} {'Diff-med':>9} {'EER':>7} {'Thr':>5}")
    print("-" * 70)
    for r in results:
        print(f"{r['name']:<22} {r['same_mean']:>9.4f} {r['same_median']:>9.4f} "
              f"{r['diff_mean']:>9.4f} {r['diff_median']:>9.4f} "
              f"{r['eer']:>6.1%} {r['eer_thr']:>5.2f}")


if __name__ == "__main__":
    main()
