use serde::Deserialize;

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(default)]
pub struct Settings {
    pub server: ServerConfig,
    pub log: LogConfig,
    pub vad: VadConfig,
    pub whisper: WhisperConfig,
    pub speaker_id: SpeakerIdConfig,
    pub upstream: UpstreamConfig,
    pub ai_memory: AiMemoryConfig,
    pub speaker_matcher: SpeakerMatcherConfig,
    pub tts: TtsConfig,
    pub embedding: EmbeddingConfig,
    pub session: SessionConfig,
    pub dev: DevConfig,
    pub forward_errors: bool,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct LogConfig {
    pub level: String,
    pub directory: Option<String>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct VadConfig {
    pub model_path: String,
    pub sample_rate: u32,
    pub threshold: f32,
    pub min_speech_duration_ms: u64,
    pub min_silence_duration_ms: u64,
    pub audio_in_ring_ms: u32,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct WhisperConfig {
    pub url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub language: Option<String>,
    pub timeout_ms: u64,
    pub no_speech_prob_threshold: f32,
    pub avg_logprob_threshold: f32,
    pub compression_ratio_threshold: f32,
    pub without_timestamps: bool,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct SpeakerIdConfig {
    pub url: String,
    pub timeout_ms: u64,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct UpstreamConfig {
    pub url: String,
    pub timeout_ms: u64,
    pub api_key: Option<String>,
    /// Advertise NDJSON streaming support to the agent (Accept header).
    pub streaming: bool,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct AiMemoryConfig {
    pub url: String,
    pub agent_id: String,
    pub timeout_ms: u64,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct SpeakerMatcherConfig {
    pub match_threshold: f64,
    pub cache_size: usize,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct TtsConfig {
    pub url: String,
    pub timeout_ms: u64,
    pub voice: String,
    pub max_new_tokens: Option<u32>,
    pub initial_codec_chunk_frames: Option<u32>,
    pub flush_ms: u64,
    pub initial_buffer_ms: u64,
    /// Minimum characters before a sentence chunk is sent to TTS.
    pub sentence_min_chars: usize,
    /// Hard split threshold for unterminated text.
    pub sentence_max_chars: usize,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct EmbeddingConfig {
    pub min_duration_ms: u64,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct SessionConfig {
    pub min_turn_duration_ms: u64,
    pub min_turn_words: usize,
}

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(default)]
pub struct DevConfig {
    pub use_mocks: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 3000,
        }
    }
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            level: "info".into(),
            directory: None,
        }
    }
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            model_path: "silero_vad.onnx".into(),
            sample_rate: 16000,
            threshold: 0.5,
            min_speech_duration_ms: 250,
            min_silence_duration_ms: 500,
            audio_in_ring_ms: 30000,
        }
    }
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:9000/v1".into(),
            api_key: None,
            model: "whisper-1".into(),
            language: None,
            timeout_ms: 30000,
            no_speech_prob_threshold: 0.5,
            avg_logprob_threshold: -1.0,
            compression_ratio_threshold: 2.0,
            without_timestamps: true,
        }
    }
}

impl Default for SpeakerIdConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:3001/embed".into(),
            timeout_ms: 10000,
        }
    }
}

impl Default for UpstreamConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:3002".into(),
            // Covers the whole streamed body, i.e. full LLM generation time.
            timeout_ms: 60000,
            api_key: None,
            streaming: true,
        }
    }
}

impl Default for AiMemoryConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:3000".into(),
            agent_id: "audio-pipeline".into(),
            timeout_ms: 10000,
        }
    }
}

impl Default for SpeakerMatcherConfig {
    fn default() -> Self {
        Self {
            match_threshold: 0.5,
            cache_size: 32,
        }
    }
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8000".into(),
            timeout_ms: 60000,
            voice: "casual_female".into(),
            max_new_tokens: None,
            initial_codec_chunk_frames: None,
            flush_ms: 200,
            initial_buffer_ms: 500,
            sentence_min_chars: 20,
            sentence_max_chars: 400,
        }
    }
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            min_duration_ms: 1000,
        }
    }
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            min_turn_duration_ms: 500,
            min_turn_words: 2,
        }
    }
}

impl Settings {
    /// Load settings from `CONFIG_PATH` (default `config.toml`) and merge
    /// environment variable overrides.
    ///
    /// # Errors
    ///
    /// Returns an error if the configuration file exists but cannot be read or
    /// parsed.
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
        from_env(&mut self.vad.model_path, "VAD_MODEL_PATH");
        from_env(&mut self.vad.sample_rate, "VAD_SAMPLE_RATE");
        from_env(&mut self.vad.threshold, "VAD_THRESHOLD");
        from_env(
            &mut self.vad.min_speech_duration_ms,
            "VAD_MIN_SPEECH_DURATION_MS",
        );
        from_env(
            &mut self.vad.min_silence_duration_ms,
            "VAD_MIN_SILENCE_DURATION_MS",
        );
        from_env(&mut self.vad.audio_in_ring_ms, "VAD_AUDIO_IN_RING_MS");
        from_env(&mut self.whisper.url, "WHISPER_URL");
        if let Ok(val) = std::env::var("WHISPER_API_KEY") {
            self.whisper.api_key = if val.is_empty() { None } else { Some(val) };
        }
        from_env(&mut self.whisper.model, "WHISPER_MODEL");
        if let Ok(val) = std::env::var("WHISPER_LANGUAGE") {
            self.whisper.language = if val.is_empty() { None } else { Some(val) };
        }
        from_env(&mut self.whisper.timeout_ms, "WHISPER_TIMEOUT_MS");
        from_env(&mut self.speaker_id.url, "SPEAKER_ID_URL");
        from_env(&mut self.speaker_id.timeout_ms, "SPEAKER_ID_TIMEOUT_MS");
        from_env(&mut self.upstream.url, "UPSTREAM_URL");
        from_env(&mut self.upstream.timeout_ms, "UPSTREAM_TIMEOUT_MS");
        if let Ok(val) = std::env::var("UPSTREAM_API_KEY") {
            self.upstream.api_key = if val.is_empty() { None } else { Some(val) };
        }
        from_env(&mut self.upstream.streaming, "UPSTREAM_STREAMING");
        from_env(&mut self.ai_memory.url, "AI_MEMORY_URL");
        from_env(&mut self.ai_memory.agent_id, "AI_MEMORY_AGENT_ID");
        from_env(&mut self.ai_memory.timeout_ms, "AI_MEMORY_TIMEOUT_MS");
        from_env(
            &mut self.speaker_matcher.match_threshold,
            "SPEAKER_MATCH_THRESHOLD",
        );
        from_env(
            &mut self.speaker_matcher.cache_size,
            "SPEAKER_MATCH_CACHE_SIZE",
        );
        from_env(&mut self.tts.url, "TTS_URL");
        from_env(&mut self.tts.timeout_ms, "TTS_TIMEOUT_MS");
        from_env(&mut self.tts.voice, "TTS_VOICE");
        from_env_option(&mut self.tts.max_new_tokens, "TTS_MAX_NEW_TOKENS");
        from_env_option(
            &mut self.tts.initial_codec_chunk_frames,
            "TTS_INITIAL_CODEC_CHUNK_FRAMES",
        );
        from_env(&mut self.tts.flush_ms, "TTS_FLUSH_MS");
        from_env(
            &mut self.tts.initial_buffer_ms,
            "TTS_INITIAL_BUFFER_MS",
        );
        from_env(
            &mut self.tts.sentence_min_chars,
            "TTS_SENTENCE_MIN_CHARS",
        );
        from_env(
            &mut self.tts.sentence_max_chars,
            "TTS_SENTENCE_MAX_CHARS",
        );
        from_env(
            &mut self.embedding.min_duration_ms,
            "EMBEDDING_MIN_DURATION_MS",
        );
        from_env(
            &mut self.session.min_turn_duration_ms,
            "SESSION_MIN_TURN_DURATION_MS",
        );
        from_env(
            &mut self.session.min_turn_words,
            "SESSION_MIN_TURN_WORDS",
        );
        from_env(&mut self.dev.use_mocks, "DEV_USE_MOCKS");
        from_env(&mut self.forward_errors, "PIPELINE_FORWARD_ERRORS");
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

fn from_env_option<T: std::str::FromStr>(field: &mut Option<T>, name: &str) {
    if let Ok(val) = std::env::var(name) {
        if val.is_empty() {
            *field = None;
        } else if let Ok(parsed) = val.parse() {
            *field = Some(parsed);
        } else {
            eprintln!("warning: ignoring invalid {name}: {val}");
        }
    }
}
