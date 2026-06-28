use std::collections::HashMap;
use async_trait::async_trait;
use tokio::sync::Mutex;
use tracing::{debug, info};
use uuid::Uuid;

use crate::ai_memory::{AiMemoryClient, SpeakerRole};
use crate::config::SpeakerMatcherConfig;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeakerMatch {
    pub id: Uuid,
    pub role: SpeakerRole,
    pub label: Option<String>,
}

#[async_trait]
pub trait SpeakerMatcher: Send + Sync {
    /// Identify a speaker by embedding. Returns the matched speaker (possibly newly enrolled).
    async fn identify(&self, embedding: &[f32]) -> anyhow::Result<SpeakerMatch>;

    /// Enroll an agent voice and return the new profile id.
    async fn enroll_agent(&self, embedding: &[f32], label: &str) -> anyhow::Result<Uuid>;

    /// Enroll a user voice and return the new profile id.
    async fn enroll_user(&self, embedding: &[f32], label: &str) -> anyhow::Result<Uuid>;

    /// Set the display label on an existing profile.
    async fn set_label(&self, id: Uuid, label: &str) -> anyhow::Result<()>;
}

pub struct AiMemorySpeakerMatcher {
    config: SpeakerMatcherConfig,
    ai_memory: AiMemoryClient,
    cache: Mutex<HashMap<Uuid, SpeakerMatch>>,
}

impl AiMemorySpeakerMatcher {
    pub fn new(config: SpeakerMatcherConfig, ai_memory: AiMemoryClient) -> Self {
        let cache_size = config.cache_size;
        Self {
            config,
            ai_memory,
            cache: Mutex::new(HashMap::with_capacity(cache_size)),
        }
    }

    async fn cache(&self, speaker: SpeakerMatch) {
        let mut cache = self.cache.lock().await;
        if cache.len() >= self.config.cache_size && !cache.contains_key(&speaker.id) {
            // Simple eviction: remove first key.
            let first = cache.keys().next().copied();
            if let Some(key) = first {
                cache.remove(&key);
            }
        }
        cache.insert(speaker.id, speaker);
    }
}

#[async_trait]
impl SpeakerMatcher for AiMemorySpeakerMatcher {
    async fn identify(&self, embedding: &[f32]) -> anyhow::Result<SpeakerMatch> {
        let search = self
            .ai_memory
            .search(embedding, 1, Some(self.config.match_threshold))
            .await?;

        if let Some(best) = search.into_iter().next() {
            let label = best.data.label.clone();
            debug!(speaker_id = %best.id, ?label, distance = best.distance, "speaker matched");
            let matched = SpeakerMatch {
                id: best.id,
                role: best.data.role,
                label,
            };
            self.cache(matched.clone()).await;
            return Ok(matched);
        }

        // No match: enroll as a new user.
        let id = self
            .ai_memory
            .insert_profile(embedding.to_vec(), SpeakerRole::User, None)
            .await?;
        info!(speaker_id = %id, "enrolled new user speaker");

        let matched = SpeakerMatch {
            id,
            role: SpeakerRole::User,
            label: None,
        };
        self.cache(matched.clone()).await;
        Ok(matched)
    }

    async fn enroll_agent(&self, embedding: &[f32], label: &str) -> anyhow::Result<Uuid> {
        let id = self
            .ai_memory
            .insert_profile(
                embedding.to_vec(),
                SpeakerRole::Agent,
                Some(label.into()),
            )
            .await?;
        info!(speaker_id = %id, label, "enrolled agent speaker");
        Ok(id)
    }

    async fn enroll_user(&self, embedding: &[f32], label: &str) -> anyhow::Result<Uuid> {
        let id = self
            .ai_memory
            .insert_profile(
                embedding.to_vec(),
                SpeakerRole::User,
                Some(label.into()),
            )
            .await?;
        info!(speaker_id = %id, label, "enrolled user speaker");
        Ok(id)
    }

    async fn set_label(&self, id: Uuid, label: &str) -> anyhow::Result<()> {
        use crate::ai_memory::ProfileData;
        let data = serde_json::to_value(ProfileData {
            label: Some(label.into()),
            role: SpeakerRole::User,
        })?;
        self.ai_memory.update_item_data(id, data).await?;
        info!(speaker_id = %id, label, "updated speaker label");
        self.cache.lock().await.remove(&id);
        Ok(())
    }
}

pub struct MockSpeakerMatcher {
    next_id: Mutex<Uuid>,
}

impl MockSpeakerMatcher {
    pub fn new() -> Self {
        Self {
            next_id: Mutex::new(Uuid::nil()),
        }
    }

    async fn next_id(&self) -> Uuid {
        let mut id = self.next_id.lock().await;
        *id = Uuid::from_u128(id.as_u128() + 1);
        *id
    }
}

impl Default for MockSpeakerMatcher {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl SpeakerMatcher for MockSpeakerMatcher {
    async fn identify(&self, _embedding: &[f32]) -> anyhow::Result<SpeakerMatch> {
        Ok(SpeakerMatch {
            id: self.next_id().await,
            role: SpeakerRole::User,
            label: None,
        })
    }

    async fn enroll_agent(&self, _embedding: &[f32], _label: &str) -> anyhow::Result<Uuid> {
        Ok(self.next_id().await)
    }

    async fn enroll_user(&self, _embedding: &[f32], _label: &str) -> anyhow::Result<Uuid> {
        Ok(self.next_id().await)
    }

    async fn set_label(&self, _id: Uuid, _label: &str) -> anyhow::Result<()> {
        Ok(())
    }
}
