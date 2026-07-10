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
    #[must_use]
    pub fn new(
        threshold: f32,
        min_speech_duration_ms: u64,
        min_silence_duration_ms: u64,
        sample_rate: u32,
    ) -> Self {
        let ms_to_samples = |ms: u64| {
            usize::try_from((u128::from(ms) * u128::from(sample_rate)) / 1000).unwrap_or(usize::MAX)
        };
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
            VadSegment {
                start_sample: start,
                end_sample: end,
            }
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
            let rms = (chunk.iter().map(|s| f32::from(*s).powi(2)).sum::<f32>()
                / f32::from(u16::try_from(chunk.len().max(1)).unwrap_or(1)))
            .sqrt();
            let is_speech = rms > self.threshold;
            let chunk_start = self.sample_clock;
            let chunk_end = self.sample_clock + chunk.len();

            trace!(chunk_start, chunk_end, rms, is_speech, "mock vad frame");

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

    fn square_wave(freq_hz: u32, duration_ms: u32, sample_rate: u32) -> Vec<i16> {
        let num_samples = (usize::try_from(duration_ms).unwrap_or(usize::MAX)
            * usize::try_from(sample_rate).unwrap_or(usize::MAX))
            / 1000;
        let period = (usize::try_from(sample_rate).unwrap_or(usize::MAX)
            / usize::try_from(freq_hz).unwrap_or(usize::MAX))
        .max(1);
        let half_period = (period / 2).max(1);
        (0..num_samples)
            .map(|i| {
                if (i / half_period) % 2 == 0 {
                    10000
                } else {
                    -10000
                }
            })
            .collect()
    }

    fn silence(duration_ms: u32, sample_rate: u32) -> Vec<i16> {
        let num_samples = (usize::try_from(duration_ms).unwrap_or(usize::MAX)
            * usize::try_from(sample_rate).unwrap_or(usize::MAX))
            / 1000;
        vec![0i16; num_samples]
    }

    #[test]
    fn test_mock_vad_detects_speech() {
        let mut vad = MockVad::new(500.0, 200, 300, 16000);
        let mut audio = Vec::new();
        audio.extend(silence(500, 16000));
        audio.extend(square_wave(440, 1000, 16000));
        audio.extend(silence(500, 16000));

        let segments = vad.process(&audio, 16000).unwrap();
        assert_eq!(segments.len(), 1);
        let seg = segments[0];
        assert!(seg.start_sample > 0);
        assert!(seg.end_sample > seg.start_sample);
    }
}
