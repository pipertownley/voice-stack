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

    let purge_storage = storage.clone();
    let purge_min: usize = std::env::var("EMBEDDING_POOL_MIN_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let purge_days: u32 = std::env::var("EMBEDDING_POOL_WINDOW_DAYS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
            match purge_storage
                .purge_old_embeddings(purge_min, purge_days)
                .await
            {
                Ok(count) if count > 0 => tracing::info!(count, "purged old voice embeddings"),
                Ok(_) => {}
                Err(e) => tracing::warn!(error = %e, "embedding purge failed"),
            }
        }
    });

    let state = crate::state::AppState::new(settings, std::sync::Arc::new(storage));

    crate::server::serve(state).await
}
