use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

pub struct TracingGuard(#[allow(dead_code)] Option<WorkerGuard>);

pub fn init_tracing(level: &str, directory: Option<&str>) -> TracingGuard {
    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level));

    if let Some(dir) = directory {
        let appender = tracing_appender::rolling::daily(dir, "speaker-id.log");
        let (non_blocking, guard) = tracing_appender::non_blocking(appender);

        let file_layer = tracing_subscriber::fmt::layer()
            .json()
            .with_writer(non_blocking)
            .with_target(true)
            .with_current_span(false);

        let stdout_layer = tracing_subscriber::fmt::layer()
            .pretty().with_target(true);

        tracing_subscriber::registry()
            .with(env_filter)
            .with(file_layer)
            .with(stdout_layer)
            .init();

        TracingGuard(Some(guard))
    } else {
        let stdout_layer = tracing_subscriber::fmt::layer()
            .pretty().with_target(true);

        tracing_subscriber::registry()
            .with(env_filter)
            .with(stdout_layer)
            .init();

        TracingGuard(None)
    }
}
