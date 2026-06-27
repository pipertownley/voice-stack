use tch::{CModule, IValue, Kind, Tensor};

#[cfg(test)]
use tch::Device;

#[cfg(test)]
const MODEL_PATH: &str = "speaker_cnn.pt";
#[cfg(test)]
const MEL_FBANK_PATH: &str = "mel_fbank.bin";

const N_FFT: i64 = 400;
const HOP_LENGTH: i64 = 200;
const WIN_LENGTH: i64 = 400;
const N_MELS: i64 = 64;
const MAX_LEN: i64 = 48000;
const N_FREQS: i64 = N_FFT / 2 + 1;

#[cfg(test)]
const NUM_SPEAKERS: i64 = 251;
#[cfg(test)]
const EMBEDDING_DIM: i64 = 128;

pub struct SpeakerModel {
    module: CModule,
    mel_fbank: Tensor,
}

impl SpeakerModel {
    pub fn load(path: &str, mel_fbank_path: &str) -> anyhow::Result<Self> {
        let module = CModule::load(path)?;
        let mel_fbank = load_mel_filterbank(mel_fbank_path)?;
        Ok(Self { module, mel_fbank })
    }

    #[cfg(test)]
    pub fn load_default() -> anyhow::Result<Self> {
        Self::load(MODEL_PATH, MEL_FBANK_PATH)
    }

    fn mel_spectrogram(&self, waveform: &Tensor) -> Tensor {
        let waveform = waveform.to_kind(Kind::Float);
        let device = waveform.device();

        // mono: (batch, samples) — average channels if needed
        let mono = if waveform.size()[1] > 1 {
            waveform.mean_dim(1i64, false, Kind::Float)
        } else {
            waveform.squeeze_dim(1)
        };

        // Pad or truncate to MAX_LEN
        let n = mono.size()[1];
        let mono = if n > MAX_LEN {
            mono.narrow(1, 0, MAX_LEN)
        } else if n < MAX_LEN {
            let padded = Tensor::zeros([mono.size()[0], MAX_LEN], (Kind::Float, device));
            padded.slice(1, 0, n, 1).copy_(&mono);
            padded
        } else {
            mono
        };

        // STFT (return_complex=true to avoid deprecation warning)
        // tch 0.22's stft_center passes align_to_window=false, which libtorch 2.9
        // rejects when center=true. Replicate center=true by reflect-padding manually
        // and calling stft with center implied false.
        let window = Tensor::hann_window(WIN_LENGTH, (Kind::Float, device));
        let mono = mono.pad(&[N_FFT / 2, N_FFT / 2], "reflect", None);
        let spec = mono.stft(
            N_FFT, HOP_LENGTH, WIN_LENGTH,
            Some(&window), false, true, true, false,
        );
        // spec: (batch, freq, time) complex

        // Power spectrogram: |complex|
        let mag = spec.abs().square();
        // mag: (batch, freq, time)

        // Apply mel filterbank
        let mel = self.mel_fbank.matmul(&mag);
        // mel: (batch, n_mels, time)

        // log(mel + 1e-9)
        let eps = Tensor::from(1e-9_f64).to_device(device);
        let mel = (mel + eps).log();

        // Add channel dim: (batch, 1, n_mels, time)
        mel.unsqueeze(1)
    }

    pub fn forward(&self, waveform: &Tensor) -> anyhow::Result<(Tensor, Tensor)> {
        let mel = self.mel_spectrogram(waveform);
        let ivalue = self.module.forward_is(&[IValue::from(mel)])?;
        let (logits, embedding): (Tensor, Tensor) = ivalue.try_into()?;
        Ok((logits, embedding))
    }

    pub fn decode_pcm(bytes: &[u8]) -> anyhow::Result<Tensor> {
        if bytes.len() % 2 != 0 {
            anyhow::bail!("PCM data length must be even, got {}", bytes.len());
        }
        let samples: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
            .collect();
        Ok(Tensor::from_slice(&samples)
            .unsqueeze(0)
            .unsqueeze(0)
            .to_kind(Kind::Float))
    }

    pub fn embed(&self, pcm_bytes: &[u8]) -> anyhow::Result<Tensor> {
        let waveform = Self::decode_pcm(pcm_bytes)?;
        let (_, embedding) = self.forward(&waveform)?;
        Ok(embedding.flatten(0, -1))
    }
}

fn load_mel_filterbank(path: &str) -> anyhow::Result<Tensor> {
    let bytes = std::fs::read(path)?;
    let expected = N_MELS as usize * N_FREQS as usize * 4;
    if bytes.len() < expected {
        anyhow::bail!(
            "mel filterbank file too short: {} bytes, expected at least {expected}",
            bytes.len(),
        );
    }
    let n: usize = N_MELS as usize * N_FREQS as usize;
    let mut data = vec![0.0_f32; n];
    for (i, chunk) in bytes.chunks_exact(4).enumerate().take(n) {
        data[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(Tensor::from_slice(&data)
        .reshape([N_MELS, N_FREQS])
        .to_kind(Kind::Float))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_model() {
        let model = SpeakerModel::load_default().expect("Failed to load model");
        let dummy = Tensor::randn([1, 1, 48000], (Kind::Float, Device::Cpu));
        let (logits, embedding) = model.forward(&dummy).unwrap();
        assert_eq!(logits.size(), &[1, NUM_SPEAKERS]);
        assert_eq!(embedding.size(), &[1, EMBEDDING_DIM]);
    }

    #[test]
    fn test_decode_pcm() {
        let silence = vec![0u8; 96000];
        let tensor = SpeakerModel::decode_pcm(&silence).unwrap();
        assert_eq!(tensor.size(), &[1, 1, 48000]);
        let sum: f64 = tensor.sum(Kind::Float).double_value(&[]);
        assert!(sum.abs() < 1e-6);
    }

    #[test]
    fn test_decode_pcm_odd_length_errors() {
        let result = SpeakerModel::decode_pcm(&[0u8; 1]);
        assert!(result.is_err());
    }

    #[test]
    fn test_mel_filterbank_has_correct_shape() {
        let fbank = load_mel_filterbank(MEL_FBANK_PATH).unwrap();
        assert_eq!(fbank.size(), &[N_MELS, N_FREQS]);
        let sum: f64 = fbank.sum(Kind::Float).double_value(&[]);
        assert!(sum > 0.0);
    }

    #[test]
    fn test_forward_random_input() {
        let model = SpeakerModel::load_default().expect("Failed to load model");
        let random = Tensor::randn([1, 1, 48000], (Kind::Float, Device::Cpu));
        let (logits, embedding) = model.forward(&random).unwrap();
        assert_eq!(logits.size(), &[1, NUM_SPEAKERS]);
        assert_eq!(embedding.size(), &[1, EMBEDDING_DIM]);
    }
}
