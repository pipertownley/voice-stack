use std::str::FromStr;
use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

pub struct TracingGuard {
    _guard: Option<WorkerGuard>,
}

/// Initialize tracing with the given level and optional log directory.
///
/// # Errors
///
/// Returns an error if the log directory cannot be created or the tracing
/// subscriber cannot be initialized.
pub fn init(level: &str, directory: Option<&str>) -> anyhow::Result<TracingGuard> {
    let env_filter = EnvFilter::from_str(level).unwrap_or_else(|_| EnvFilter::new("info"));

    if let Some(dir) = directory {
        std::fs::create_dir_all(dir)?;
        let file_appender = tracing_appender::rolling::daily(dir, "audio-pipeline.log");
        let (non_blocking, guard) = tracing_appender::non_blocking(file_appender);
        let fmt_layer = tracing_subscriber::fmt::layer()
            .with_target(true)
            .with_span_events(FmtSpan::CLOSE)
            .json()
            .with_writer(non_blocking)
            .with_filter(env_filter);
        tracing_subscriber::registry().with(fmt_layer).try_init()?;
        Ok(TracingGuard {
            _guard: Some(guard),
        })
    } else {
        let fmt_layer = tracing_subscriber::fmt::layer()
            .with_target(true)
            .with_span_events(FmtSpan::CLOSE)
            .json()
            .with_writer(std::io::stdout)
            .with_filter(env_filter);
        tracing_subscriber::registry().with(fmt_layer).try_init()?;
        Ok(TracingGuard { _guard: None })
    }
}
