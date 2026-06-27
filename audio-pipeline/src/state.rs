use std::sync::Arc;

use crate::config::Settings;
use crate::speaker::SpeakerMatcher;
use crate::speaker_id::SpeakerIdClient;
use crate::upstream::UpstreamSender;
use crate::whisper::WhisperClient;

#[derive(Clone)]
pub struct AppState {
    pub settings: Settings,
    pub http_client: reqwest::Client,
    pub whisper: Arc<dyn WhisperClient>,
    pub speaker_id: Arc<dyn SpeakerIdClient>,
    pub speaker_matcher: Arc<dyn SpeakerMatcher>,
    pub upstream: Arc<dyn UpstreamSender>,
}

impl AppState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        settings: Settings,
        whisper: Arc<dyn WhisperClient>,
        speaker_id: Arc<dyn SpeakerIdClient>,
        speaker_matcher: Arc<dyn SpeakerMatcher>,
        upstream: Arc<dyn UpstreamSender>,
    ) -> Self {
        let http_client = reqwest::Client::new();
        Self {
            settings,
            http_client,
            whisper,
            speaker_id,
            speaker_matcher,
            upstream,
        }
    }
}
