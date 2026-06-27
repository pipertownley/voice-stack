import os, torch, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../diarize'))
from model import SpeakerEmbeddingCNN

model = SpeakerEmbeddingCNN(251)
state = torch.load(
    os.path.join(os.path.dirname(__file__), '../diarize/model/speakerCNN.plt'),
    map_location=torch.device('cpu'),
    weights_only=True,
)
model.load_state_dict(state)
model.eval()

# Trace only the CNN part (takes mel spectrogram as input)
dummy_mel = torch.randn(1, 1, 64, 301)
traced = torch.jit.trace(model, dummy_mel)
out_path = os.path.join(os.path.dirname(__file__), 'speaker_cnn.pt')
traced.save(out_path)
print(f"Saved CNN-only traced model to {out_path}")

out_logits, out_emb = traced(dummy_mel)
print(f"Logits: {out_logits.shape}, Embedding: {out_emb.shape}")

# Verify with real data
import wave, numpy as np
with wave.open(os.path.join(os.path.dirname(__file__), '../diarize/test1.wav'), 'rb') as wf:
    frames = wf.readframes(wf.getnframes())
    wav = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    wav = torch.from_numpy(wav).float().unsqueeze(0)

from model import mel_spectrogram
mel = mel_spectrogram(wav, 16000).unsqueeze(0)
with torch.no_grad():
    logits, emb = traced(mel)
print(f"Real audio - Logits nan: {torch.isnan(logits).any().item()}, Emb nan: {torch.isnan(emb).any().item()}")
