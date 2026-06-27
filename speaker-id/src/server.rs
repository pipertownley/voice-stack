use crate::router;
use crate::state::AppState;

pub async fn serve(state: AppState) -> anyhow::Result<()> {
    let host = &state.settings.server.host;
    let port = state.settings.server.port;
    let addr_str = format!("{host}:{port}");
    let addr = tokio::net::lookup_host(&addr_str)
        .await?
        .next()
        .ok_or_else(|| anyhow::anyhow!("could not resolve {addr_str}"))?;
    let router = router::new(state);

    tracing::info!("listening on {addr}");

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => tracing::info!("received SIGINT"),
        () = terminate => tracing::info!("received SIGTERM"),
    }
}
