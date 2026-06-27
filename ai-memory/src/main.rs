mod agent;
mod config;
mod error;
mod handler;
mod router;
mod server;
mod state;
mod store;
mod telemetry;

use crate::store::StorageBackend;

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

    let pool = sqlx::PgPool::connect(&settings.database.url).await?;
    let storage = crate::store::PostgresStorage::new(pool);
    storage.initialize().await?;

    let state = crate::state::AppState::new(settings, std::sync::Arc::new(storage));

    crate::server::serve(state).await
}
