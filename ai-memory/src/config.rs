use serde::Deserialize;

#[derive(Debug, Deserialize, Clone, Default)]
#[serde(default)]
pub struct Settings {
    pub server: ServerConfig,
    pub log: LogConfig,
    pub database: DatabaseConfig,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 3000,
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct LogConfig {
    pub level: String,
    pub directory: Option<String>,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            level: "info".into(),
            directory: None,
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct DatabaseConfig {
    pub url: String,
}

impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            url: "postgres://postgres:postgres@localhost:5432/ai_memory".into(),
        }
    }
}

impl Settings {
    pub fn load() -> anyhow::Result<Self> {
        let config_path = std::env::var("CONFIG_PATH").unwrap_or_else(|_| "config.toml".into());

        let mut settings: Self = match std::fs::read_to_string(&config_path) {
            Ok(content) => toml::from_str(&content)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Settings::default(),
            Err(e) => return Err(e.into()),
        };

        settings.merge_env();
        Ok(settings)
    }

    fn merge_env(&mut self) {
        from_env(&mut self.server.host, "SERVER_HOST");
        from_env(&mut self.server.port, "SERVER_PORT");
        from_env(&mut self.log.level, "LOG_LEVEL");
        if let Ok(val) = std::env::var("LOG_DIRECTORY") {
            self.log.directory = if val.is_empty() { None } else { Some(val) };
        }
        from_env(&mut self.database.url, "DATABASE_URL");
    }
}

fn from_env<T: std::str::FromStr>(field: &mut T, name: &str) {
    if let Ok(val) = std::env::var(name) {
        if let Ok(parsed) = val.parse() {
            *field = parsed;
        } else {
            eprintln!("warning: ignoring invalid {name}: {val}");
        }
    }
}
