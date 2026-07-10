use std::sync::Arc;

use audio_pipeline::ai_memory::AiMemoryClient;
use audio_pipeline::config::Settings;
use audio_pipeline::router;
use audio_pipeline::server;
use audio_pipeline::speaker::{AiMemorySpeakerMatcher, MockSpeakerMatcher};
use audio_pipeline::speaker_id::http::HttpSpeakerIdClient;
use audio_pipeline::speaker_id::mock::MockSpeakerIdClient;
use audio_pipeline::state::AppState;
use audio_pipeline::telemetry;
use audio_pipeline::upstream::http::HttpUpstreamSender;
use audio_pipeline::upstream::mock::MockUpstreamSender;
use audio_pipeline::whisper::mock::MockWhisperClient;
use audio_pipeline::whisper::openai::OpenAiWhisperClient;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let settings = Settings::load()?;

    let _telemetry_guard = telemetry::init(&settings.log.level, settings.log.directory.as_deref())?;

    let http = reqwest::Client::new();

    let whisper: Arc<dyn audio_pipeline::whisper::WhisperClient> = if settings.dev.use_mocks {
        Arc::new(MockWhisperClient::new("hello from mock whisper"))
    } else {
        Arc::new(OpenAiWhisperClient::new(
            http.clone(),
            settings.whisper.clone(),
        ))
    };

    let speaker_id: Arc<dyn audio_pipeline::speaker_id::SpeakerIdClient> = if settings.dev.use_mocks
    {
        Arc::new(MockSpeakerIdClient::new(vec![0.1; 128]))
    } else {
        Arc::new(HttpSpeakerIdClient::new(
            http.clone(),
            settings.speaker_id.clone(),
        ))
    };

    let upstream: Arc<dyn audio_pipeline::upstream::UpstreamSender> = if settings.dev.use_mocks {
        Arc::new(MockUpstreamSender::new())
    } else {
        Arc::new(HttpUpstreamSender::new(
            http.clone(),
            settings.upstream.clone(),
        ))
    };

    let speaker_matcher: Arc<dyn audio_pipeline::speaker::SpeakerMatcher> =
        if settings.dev.use_mocks {
            Arc::new(MockSpeakerMatcher::new())
        } else {
            let ai_memory = AiMemoryClient::new(http.clone(), settings.ai_memory.clone());
            Arc::new(AiMemorySpeakerMatcher::new(
                settings.speaker_matcher.clone(),
                ai_memory,
            ))
        };

    let state = AppState::new(
        settings.clone(),
        http,
        whisper,
        speaker_id,
        speaker_matcher,
        upstream,
    );
    let app = router::new(state);

    server::serve(app, &settings.server.host, settings.server.port).await?;

    Ok(())
}
