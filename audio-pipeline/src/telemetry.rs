use std::str::FromStr;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

pub fn init(level: &str, directory: Option<&str>) -> anyhow::Result<()> {
    let env_filter =
        EnvFilter::from_str(level).unwrap_or_else(|_| EnvFilter::new("info"));

    match directory {
        Some(dir) => {
            std::fs::create_dir_all(dir)?;
            let file_appender = tracing_appender::rolling::daily(dir, "audio-pipeline.log");
            let (non_blocking, _guard) = tracing_appender::non_blocking(file_appender);
            // Keep guard alive for the process lifetime.
            Box::leak(Box::new(_guard));
            let fmt_layer = tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_span_events(FmtSpan::CLOSE)
                .json()
                .with_writer(non_blocking)
                .with_filter(env_filter);
            tracing_subscriber::registry().with(fmt_layer).try_init()?;
        }
        None => {
            let fmt_layer = tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_span_events(FmtSpan::CLOSE)
                .json()
                .with_writer(std::io::stdout)
                .with_filter(env_filter);
            tracing_subscriber::registry().with(fmt_layer).try_init()?;
        }
    }

    Ok(())
}
