//! Silero VAD implementation.
//!
//! Adapted from the official Silero VAD Rust example:
//! https://github.com/snakers4/silero-vad/tree/master/examples/rust-example
//! Licensed under the MIT license.

use std::cmp;
use std::mem;
use std::path::Path;

use ndarray::{Array, Array1, Array2, ArrayD};
use ort::session::Session;
use ort::value::Value;

use super::{Vad, VadSegment};

const CONTEXT_SIZE_16K: usize = 64;
const CONTEXT_SIZE_8K: usize = 32;
const STATE_DIM: usize = 128;
const STATE_LAYERS: usize = 2;
const BATCH_SIZE: usize = 1;

/// ONNX-based Silero voice activity detector.
pub struct SileroVad {
    session: Session,
    sample_rate: Array1<i64>,
    /// LSTM hidden + cell state, shape [2, 1, 128].
    state: ArrayD<f32>,
    /// Trailing context prepended to the next frame.
    context: Array1<f32>,
    context_size: usize,
    /// Configuration.
    threshold: f32,
    min_speech_samples: usize,
    min_silence_samples: usize,
    /// Number of samples processed in the current session.
    sample_clock: usize,
    /// Current speech start, if inside a speech region.
    current_speech_start: Option<usize>,
    /// Samples since the last speech frame.
    silence_samples: usize,
}

impl SileroVad {
    /// Create a new Silero VAD from an ONNX model file.
    ///
    /// Only 16 kHz (and experimentally 8 kHz) input is supported by the model.
    pub fn new(
        model_path: impl AsRef<Path>,
        threshold: f32,
        min_speech_duration_ms: u64,
        min_silence_duration_ms: u64,
        sample_rate: u32,
    ) -> anyhow::Result<Self> {
        if sample_rate != 8000 && sample_rate != 16000 {
            anyhow::bail!("SileroVAD only supports 8 kHz or 16 kHz sample rates");
        }

        let session = Session::builder()?
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("failed to load Silero VAD model: {e}"))?;

        let context_size = if sample_rate == 16000 {
            CONTEXT_SIZE_16K
        } else {
            CONTEXT_SIZE_8K
        };

        let ms_to_samples = |ms: u64| (ms as u32 * sample_rate / 1000) as usize;

        Ok(Self {
            session,
            sample_rate: Array::from_shape_vec([1], vec![sample_rate as i64]).unwrap(),
            state: ArrayD::zeros([STATE_LAYERS, BATCH_SIZE, STATE_DIM].as_slice()),
            context: Array1::<f32>::zeros(context_size),
            context_size,
            threshold,
            min_speech_samples: ms_to_samples(min_speech_duration_ms),
            min_silence_samples: ms_to_samples(min_silence_duration_ms),
            sample_clock: 0,
            current_speech_start: None,
            silence_samples: 0,
        })
    }

    /// Reset internal state (e.g., on a new session).
    pub fn reset(&mut self) {
        self.state = ArrayD::zeros([STATE_LAYERS, BATCH_SIZE, STATE_DIM].as_slice());
        self.context = Array1::<f32>::zeros(self.context_size);
        self.sample_clock = 0;
        self.current_speech_start = None;
        self.silence_samples = 0;
    }

    /// Run inference on a single frame and return the speech probability.
    fn infer(&mut self, audio_frame: &[i16]) -> anyhow::Result<f32> {
        let data: Vec<f32> = audio_frame
            .iter()
            .map(|s| (*s as f32) / (i16::MAX as f32))
            .collect();

        let mut input_with_context = Vec::with_capacity(self.context_size + data.len());
        input_with_context.extend_from_slice(self.context.as_slice().unwrap());
        input_with_context.extend_from_slice(&data);

        let frame =
            Array2::<f32>::from_shape_vec([1, input_with_context.len()], input_with_context)
                .map_err(|e| anyhow::anyhow!("invalid frame shape: {e}"))?;

        let frame_value = Value::from_array(frame)?;
        let state_value = Value::from_array(mem::take(&mut self.state))?;
        let sr_value = Value::from_array(self.sample_rate.clone())?;

        let outputs = self
            .session
            .run([(&frame_value).into(), (&state_value).into(), (&sr_value).into()])
            .map_err(|e| anyhow::anyhow!("ONNX inference failed: {e}"))?;

        // Extract updated state.
        let (shape, state_data) = outputs["stateN"].try_extract_tensor::<f32>()?;
        let shape_usize: Vec<usize> = shape.as_ref().iter().map(|&d| d as usize).collect();
        self.state = ArrayD::from_shape_vec(shape_usize.as_slice(), state_data.to_vec())
            .map_err(|e| anyhow::anyhow!("invalid state shape: {e}"))?;

        // Update context with the trailing samples from this frame.
        if data.len() >= self.context_size {
            self.context = Array1::from_vec(data[data.len() - self.context_size..].to_vec());
        }

        let prob = *outputs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("failed to extract output: {e}"))?
            .1
            .first()
            .ok_or_else(|| anyhow::anyhow!("empty VAD output"))?;

        Ok(prob)
    }

    /// Process one frame and update the state machine, returning a completed segment if any.
    fn process_frame(&mut self, frame: &[i16]) -> Option<VadSegment> {
        let prob = match self.infer(frame) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(error = %e, "Silero VAD inference failed; treating frame as silence");
                0.0
            }
        };

        let frame_len = frame.len();
        let chunk_start = self.sample_clock;
        let chunk_end = self.sample_clock + frame_len;
        self.sample_clock = chunk_end;

        let is_speech = prob > self.threshold;

        tracing::trace!(chunk_start, chunk_end, prob, is_speech, "silero vad frame");
        let max_amp = frame.iter().map(|s| s.abs()).max().unwrap_or(0);
        tracing::debug!(chunk_start, prob, max_amp, is_speech, "vad frame detail");

        match (self.current_speech_start, is_speech) {
            (None, true) => {
                self.current_speech_start = Some(chunk_start);
                self.silence_samples = 0;
                None
            }
            (Some(_), true) => {
                self.silence_samples = 0;
                None
            }
            (Some(start), false) => {
                self.silence_samples += frame_len;
                if self.silence_samples >= self.min_silence_samples {
                    let end = cmp::min(chunk_end, chunk_start + self.silence_samples);
                    if end.saturating_sub(start) >= self.min_speech_samples {
                        let segment = VadSegment { start_sample: start, end_sample: end };
                        self.current_speech_start = None;
                        self.silence_samples = 0;
                        Some(segment)
                    } else {
                        self.current_speech_start = None;
                        self.silence_samples = 0;
                        None
                    }
                } else {
                    None
                }
            }
            (None, false) => None,
        }
    }
}

impl Vad for SileroVad {
    fn flush(&mut self) -> Option<VadSegment> {
        self.current_speech_start.map(|start| {
            let end = self.sample_clock;
            self.current_speech_start = None;
            self.silence_samples = 0;
            VadSegment { start_sample: start, end_sample: end }
        })
    }

    fn speech_ongoing(&self) -> bool {
        self.current_speech_start.is_some()
    }

    fn reset_speech(&mut self) {
        self.current_speech_start = None;
        self.silence_samples = 0;
    }

    fn process(&mut self, samples: &[i16], sample_rate: u32) -> anyhow::Result<Vec<VadSegment>> {
        if sample_rate != self.sample_rate[0] as u32 {
            anyhow::bail!(
                "sample rate mismatch: model expects {}, got {}",
                self.sample_rate[0],
                sample_rate
            );
        }

        // Silero VAD expects 512-sample windows at 16 kHz (256 at 8 kHz).
        let frame_size = if sample_rate == 16000 { 512 } else { 256 };
        let mut completed = Vec::new();

        for frame in samples.chunks(frame_size) {
            if frame.len() < frame_size {
                // Buffer partial frame for next call. For simplicity, drop trailing
                // incomplete frames; the session ring buffer keeps the raw audio, so
                // the missed tail will be re-processed when more audio arrives.
                break;
            }
            if let Some(segment) = self.process_frame(frame) {
                completed.push(segment);
            }
        }

        Ok(completed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(freq: f32, duration_secs: f32, sample_rate: u32) -> Vec<i16> {
        let num_samples = (duration_secs * sample_rate as f32) as usize;
        (0..num_samples)
            .map(|i| {
                let t = i as f32 / sample_rate as f32;
                let sample = (2.0 * std::f32::consts::PI * freq * t).sin() * 10000.0;
                sample as i16
            })
            .collect()
    }

    #[test]
    #[ignore = "requires silero_vad.onnx"]
    fn test_silero_vad_runs_without_error() {
        // A pure sine wave is not speech-like, so this only verifies the model
        // loads and processes audio without panicking.
        let audio = sine_wave(440.0, 1.0, 16000);
        let mut vad = SileroVad::new("silero_vad.onnx", 0.5, 200, 300, 16000).unwrap();
        let segments = vad.process(&audio, 16000).unwrap();
        assert!(segments.is_empty());
    }
}
