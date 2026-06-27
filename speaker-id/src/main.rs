mod config;
mod error;
mod handler;
mod model;
mod router;
mod server;
mod state;
mod telemetry;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    if let Err(e) = dotenvy::dotenv() {
        if !e.not_found() {
            tracing::warn!("failed to load .env file: {e}");
        }
    }

    let settings = crate::config::Settings::load()?;
    let _guard =
        crate::telemetry::init_tracing(&settings.log.level, settings.log.directory.as_deref());

    let model = crate::model::SpeakerModel::load(&settings.model.path, &settings.model.mel_filterbank_path)?;
    let state = crate::state::AppState::new(settings, model);

    crate::server::serve(state).await
}
