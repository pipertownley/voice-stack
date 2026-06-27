#!/usr/bin/env python3
"""Fine-tune SpeakerEmbeddingCNN with ArcFace additive angular margin loss.

Usage:
    python train_arcface.py --data <path-to-librispeech-train-clean-100>
"""

import argparse
import glob
import os
import sys

import soundfile as sf
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

from model import ArcFaceLoss, SpeakerEmbeddingCNN, mel_spectrogram


class LibriSpeechDataset(Dataset):
    def __init__(self, root: str, max_len: int = 48000):
        self.files = sorted(glob.glob(os.path.join(root, "*", "*", "*.flac")))
        self.max_len = max_len
        speakers = sorted({os.path.basename(os.path.dirname(os.path.dirname(f))) for f in self.files})
        self.speaker_to_idx = {s: i for i, s in enumerate(speakers)}
        self.num_speakers = len(speakers)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        wav, sr = sf.read(path, dtype="float32")
        wav = torch.from_numpy(wav)
        mel = mel_spectrogram(wav, sr, self.max_len)
        spk = os.path.basename(os.path.dirname(os.path.dirname(path)))
        label = self.speaker_to_idx[spk]
        return mel, label


def augment_mel(mel_batch: torch.Tensor) -> torch.Tensor:
    if torch.rand(1).item() < 0.3:
        return mel_batch

    B, C, n_mels, T = mel_batch.shape
    mel = mel_batch.clone()

    for b in range(B):
        mask_len = np.random.randint(1, max(2, T // 4))
        t0 = np.random.randint(0, max(1, T - mask_len))
        mel[b, :, :, t0 : t0 + mask_len] = 0

    noise = torch.randn_like(mel) * 0.01
    mel = mel + noise
    return mel


def train_one_epoch(model, arcface, loader, optimizer, scheduler, device, augment):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for specs, labels in tqdm(loader, desc="train", leave=False):
        specs = specs.to(device)
        labels = labels.to(device)

        if augment:
            specs = augment_mel(specs)

        optimizer.zero_grad()

        embedding = model.forward_embedding(specs)
        logits = arcface(embedding, labels)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, arcface, loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for specs, labels in tqdm(loader, desc="val", leave=False):
        specs = specs.to(device)
        labels = labels.to(device)

        embedding = model.forward_embedding(specs)
        logits = arcface(embedding, labels)
        loss = F.cross_entropy(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc


def main():
    parser = argparse.ArgumentParser(description="Fine-tune with ArcFace")
    parser.add_argument("--data", required=True, help="path to LibriSpeech train-clean-100 root")
    parser.add_argument("--pretrained", default=None, help="path to pretrained speakerCNN.plt weights")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--embedding-dim", type=int, default=128, help="embedding dimension")
    parser.add_argument("--s", type=float, default=32.0, help="ArcFace scale")
    parser.add_argument("--m", type=float, default=0.20, help="ArcFace margin")
    parser.add_argument("--out", default="model/speakerCNN_arcface.plt")
    parser.add_argument("--resume", action="store_true", help="resume from checkpoint at --out")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing --out checkpoint")
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    if args.pretrained and os.path.abspath(args.out) == os.path.abspath(args.pretrained):
        sys.exit("error: --out and --pretrained must be different files")
    if os.path.exists(args.out) and not args.resume and not args.overwrite:
        sys.exit(f"error: {args.out} exists. Use --overwrite to replace or --resume to continue training")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"device: {device}")

    dataset = LibriSpeechDataset(args.data)
    n_total = len(dataset)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)
    n_test = n_total - n_train - n_val
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=2)

    num_speakers = dataset.num_speakers
    print(f"samples: {n_total}  speakers: {num_speakers}")

    model = SpeakerEmbeddingCNN(embedding_dim=args.embedding_dim)
    arcface = ArcFaceLoss(embedding_dim=args.embedding_dim, num_classes=num_speakers, s=args.s, m=args.m)

    start_epoch = 1
    best_val_acc = 0.0

    if args.resume:
        print(f"resuming from {args.out}")
        ckpt = torch.load(args.out, map_location="cpu", weights_only=True)
        if "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            arcface.load_state_dict(ckpt["arcface"])
            start_epoch = ckpt["epoch"] + 1
            best_val_acc = ckpt.get("best_val_acc", 0.0)
        else:
            model.load_state_dict(ckpt, strict=False)
            print("  (old checkpoint format, model loaded, fresh ArcFace)")
    else:
        if args.pretrained and os.path.exists(args.pretrained):
            print(f"loading pretrained weights from {args.pretrained}")
            state = torch.load(args.pretrained, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=False)
    model.to(device)
    arcface.to(device)

    params = list(model.parameters()) + list(arcface.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr,
        steps_per_epoch=len(train_loader), epochs=args.epochs,
    )

    augment = not args.no_augment

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, arcface, train_loader, optimizer, scheduler, device, augment,
        )
        val_loss, val_acc = evaluate(model, arcface, val_loader, device)

        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model": model.state_dict(),
                "arcface": arcface.state_dict(),
                "epoch": epoch,
                "best_val_acc": best_val_acc,
            }, args.out)
            print(f"  -> saved best model to {args.out}")

    ckpt = torch.load(args.out, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    test_loss, test_acc = evaluate(model, arcface, test_loader, device)
    print(f"test  loss={test_loss:.4f}  acc={test_acc:.4f}")
    print("done")


if __name__ == "__main__":
    main()
