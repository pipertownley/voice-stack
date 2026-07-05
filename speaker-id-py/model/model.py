import math
import os

import torch
import torchaudio
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int, s: float = 30.0, m: float = 0.50):
        super().__init__()
        self.s = s
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.threshold = math.cos(math.pi - m)
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embedding: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        embedding = F.normalize(embedding, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(embedding, weight)
        sine = torch.sqrt((1.0 - cosine ** 2).clamp(1e-7, 1.0))
        phi = cosine * self.cos_m - sine * self.sin_m
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        return output


class SpeakerEmbeddingCNN(nn.Module):
    def __init__(self, embedding_dim=128, dropout_rate=0.2):
        super(SpeakerEmbeddingCNN, self).__init__()

        self.conv1 = nn.Conv2d(1, embedding_dim // 4, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(embedding_dim // 4)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2))
        self.dropout1 = nn.Dropout(dropout_rate)

        self.conv2 = nn.Conv2d(embedding_dim // 4, embedding_dim // 2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(embedding_dim // 2)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2))
        self.dropout2 = nn.Dropout(dropout_rate)

        self.conv3 = nn.Conv2d(embedding_dim // 2, embedding_dim, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(embedding_dim)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=(1, 2))
        self.dropout3 = nn.Dropout(dropout_rate)

        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.embedding_layer = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        x = self.dropout1(self.pool1(self.relu1(self.bn1(self.conv1(x)))))
        x = self.dropout2(self.pool2(self.relu2(self.bn2(self.conv2(x)))))
        x = self.dropout3(self.pool3(self.relu3(self.bn3(self.conv3(x)))))

        x = self.adaptive_pool(x)
        x = self.flatten(x)

        embedding = self.embedding_layer(x)
        return embedding

    @classmethod
    def from_pretrained(cls, path: str | None = None):
        if path is None:
            path = os.path.join(os.path.dirname(__file__), "speakerCNN.plt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "model" in state:
            state = state["model"]

        embed_dim = list(state.values())[0].shape[0] if list(state.values())[0].dim() > 1 else 128
        for k, v in state.items():
            if "embedding_layer.weight" in k:
                embed_dim = v.shape[0]
                break

        model = cls(embedding_dim=embed_dim).eval()
        model.load_state_dict(state, strict=False)
        return model

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self(x), p=2, dim=1)

    def embed(self, waveform: torch.Tensor) -> list[float]:
        embedding = self.forward_embedding(mel_spectrogram(waveform).unsqueeze(0))
        return embedding.squeeze(0).tolist()


def mel_spectrogram(waveform, sr=16000, max_len=48000):
    if waveform.dim() == 2:
        waveform = waveform.mean(dim=0)
    waveform = waveform.cpu()
    if waveform.size(0) > max_len:
        waveform = waveform[:max_len]
    else:
        waveform = F.pad(waveform, (0, max_len - waveform.size(0)))
    mel_spec = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_mels=64)(
        waveform
    )
    mel_spec = torch.log(mel_spec + 1e-9)
    return mel_spec.unsqueeze(0)
