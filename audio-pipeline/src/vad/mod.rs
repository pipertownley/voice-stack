use serde::{Deserialize, Serialize};

pub mod mock;
pub mod silero;

/// A detected speech segment expressed as sample offsets since session start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VadSegment {
    pub start_sample: usize,
    pub end_sample: usize,
}

/// Voice Activity Detector trait.
///
/// Implementations are stateful: each call to `process` advances the internal
/// stream position and returns any segments that have been completed since the
/// previous call.
pub trait Vad: Send + Sync {
    /// Process a chunk of 16-bit PCM samples and return completed speech segments.
    ///
    /// # Errors
    ///
    /// Returns an error if the implementation cannot process the audio (for
    /// example, an invalid sample rate or model inference failure).
    fn process(&mut self, samples: &[i16], sample_rate: u32) -> anyhow::Result<Vec<VadSegment>>;

    /// Flush any in-progress speech segment when the stream ends.
    ///
    /// This is called once when the session closes to emit a final segment
    /// that never reached the configured silence duration.
    fn flush(&mut self) -> Option<VadSegment> {
        None
    }

    /// Whether the VAD is currently inside a speech region (started but not yet completed).
    fn speech_ongoing(&self) -> bool {
        false
    }

    /// Discard current in-progress speech tracking without changing sample clock.
    /// Used after interrupt to avoid capturing TTS echo in the next segment.
    fn reset_speech(&mut self) {}
}
