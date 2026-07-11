use std::sync::Arc;

use crate::actors::agent::AgentActorHandle;
use crate::actors::asr::AsrActorHandle;
use crate::actors::speaker_id::SpeakerIdActorHandle;
use crate::actors::tts::TtsActorHandle;
use crate::actors::vad::VadActorHandle;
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
    pub vad: VadActorHandle,
    pub asr: AsrActorHandle,
    pub speaker_id_actor: SpeakerIdActorHandle,
    pub agent: AgentActorHandle,
    pub tts: TtsActorHandle,
}
