import torch
from nemo.collections.asr.models import EncDecSpeakerLabelModel


class TitaNetEmbedder:
    def __init__(self, model: EncDecSpeakerLabelModel):
        self.model = model

    @classmethod
    def from_pretrained(cls, model_name: str = "titanet_large") -> "TitaNetEmbedder":
        model = EncDecSpeakerLabelModel.from_pretrained(model_name=model_name)
        model.eval()
        return cls(model)

    def to(self, device: torch.device) -> "TitaNetEmbedder":
        self.model = self.model.to(device)
        return self

    def embed(self, wav_path: str) -> list[float]:
        with torch.no_grad():
            embedding = self.model.get_embedding(wav_path)
        return embedding.squeeze().tolist()
