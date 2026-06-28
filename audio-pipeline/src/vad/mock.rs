use std::cmp;

use tracing::trace;

use super::{Vad, VadSegment};

/// A simple energy-based VAD for testing and scaffolding.
///
/// Considers a frame as speech when the RMS energy exceeds `threshold`.
/// Applies minimum speech and silence durations to reduce chatter.
pub struct MockVad {
    threshold: f32,
    min_speech_samples: usize,
    min_silence_samples: usize,
    /// Total samples processed so far (session sample offset).
    sample_clock: usize,
    /// If `Some(start)`, we are currently inside a speech region.
    current_speech_start: Option<usize>,
    /// Samples since the last speech frame (used to close a segment).
    silence_samples: usize,
}

impl MockVad {
    pub fn new(
        threshold: f32,
        min_speech_duration_ms: u64,
        min_silence_duration_ms: u64,
        sample_rate: u32,
    ) -> Self {
        let ms_to_samples = |ms: u64| (ms as u32 * sample_rate / 1000) as usize;
        Self {
            threshold,
            min_speech_samples: ms_to_samples(min_speech_duration_ms),
            min_silence_samples: ms_to_samples(min_silence_duration_ms),
            sample_clock: 0,
            current_speech_start: None,
            silence_samples: 0,
        }
    }
}

impl Vad for MockVad {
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

    fn process(&mut self, samples: &[i16], _sample_rate: u32) -> anyhow::Result<Vec<VadSegment>> {
        let frame_size = 160usize; // 10 ms at 16 kHz
        let mut completed = Vec::new();

        for chunk in samples.chunks(frame_size) {
            let rms = (chunk.iter().map(|s| (*s as f32).powi(2)).sum::<f32>()
                / chunk.len().max(1) as f32)
                .sqrt();
            let is_speech = rms > self.threshold;
            let chunk_start = self.sample_clock;
            let chunk_end = self.sample_clock + chunk.len();

            trace!(
                chunk_start,
                chunk_end,
                rms,
                is_speech,
                "mock vad frame"
            );

            match (self.current_speech_start, is_speech) {
                (None, true) => {
                    self.current_speech_start = Some(chunk_start);
                    self.silence_samples = 0;
                }
                (Some(start), true) => {
                    self.silence_samples = 0;
                    if chunk_end.saturating_sub(start) >= self.min_speech_samples {
                        // Keep extending; we'll close on silence.
                    }
                }
                (Some(start), false) => {
                    self.silence_samples += chunk.len();
                    if self.silence_samples >= self.min_silence_samples {
                        let end = cmp::min(chunk_end, chunk_start + self.silence_samples);
                        if end.saturating_sub(start) >= self.min_speech_samples {
                            completed.push(VadSegment {
                                start_sample: start,
                                end_sample: end,
                            });
                        }
                        self.current_speech_start = None;
                        self.silence_samples = 0;
                    }
                }
                (None, false) => {}
            }

            self.sample_clock = chunk_end;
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

    fn silence(duration_secs: f32, sample_rate: u32) -> Vec<i16> {
        let num_samples = (duration_secs * sample_rate as f32) as usize;
        vec![0i16; num_samples]
    }

    #[test]
    fn test_mock_vad_detects_speech() {
        let mut vad = MockVad::new(500.0, 200, 300, 16000);
        let mut audio = Vec::new();
        audio.extend(silence(0.5, 16000));
        audio.extend(sine_wave(440.0, 1.0, 16000));
        audio.extend(silence(0.5, 16000));

        let segments = vad.process(&audio, 16000).unwrap();
        assert_eq!(segments.len(), 1);
        let seg = segments[0];
        assert!(seg.start_sample > 0);
        assert!(seg.end_sample > seg.start_sample);
    }
}
