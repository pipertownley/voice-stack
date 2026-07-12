use async_trait::async_trait;
use tracing::{debug, info};
use uuid::Uuid;

use crate::ai_memory::{AiMemoryClient, SpeakerRole};
use crate::config::SpeakerMatcherConfig;

#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerMatch {
    pub id: Uuid,
    pub role: SpeakerRole,
    pub label: Option<String>,
}

#[async_trait]
pub trait SpeakerMatcher: Send + Sync {
    async fn identify(
        &self,
        embedding: &[f32],
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<SpeakerMatch>;

    async fn accumulate(
        &self,
        speaker_id: Uuid,
        embedding: &[f32],
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<()>;

    async fn enroll_agent(
        &self,
        embedding: &[f32],
        label: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid>;

    async fn enroll_user(
        &self,
        embedding: &[f32],
        label: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid>;

    async fn set_label(
        &self,
        id: Uuid,
        label: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid>;
}

pub struct AiMemorySpeakerMatcher {
    config: SpeakerMatcherConfig,
    ai_memory: AiMemoryClient,
}

impl AiMemorySpeakerMatcher {
    #[must_use]
    pub fn new(config: SpeakerMatcherConfig, ai_memory: AiMemoryClient) -> Self {
        Self { config, ai_memory }
    }
}

#[async_trait]
impl SpeakerMatcher for AiMemorySpeakerMatcher {
    async fn identify(
        &self,
        embedding: &[f32],
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<SpeakerMatch> {
        let result = self
            .ai_memory
            .identify_speaker(embedding, Some(self.config.match_threshold), session_id, turn_id)
            .await?;

        if let Some(m) = result {
            let role = match m.speaker_role.as_str() {
                "agent" => SpeakerRole::Agent,
                _ => SpeakerRole::User,
            };
            let label = m.speaker_name.clone();
            debug!(
                %session_id, %turn_id,
                speaker_id = %m.speaker_id,
                ?label,
                distance = m.distance,
                "speaker matched via pool search"
            );
            Ok(SpeakerMatch {
                id: m.speaker_id,
                role,
                label,
            })
        } else {
            let id = self.ai_memory.create_user_speaker(embedding, session_id, turn_id).await?;
            info!(%session_id, %turn_id, speaker_id = %id, "enrolled new user speaker");
            Ok(SpeakerMatch {
                id,
                role: SpeakerRole::User,
                label: None,
            })
        }
    }

    /// No longer averages. Just inserts the fresh embedding into the speaker's pool.
    async fn accumulate(
        &self,
        speaker_id: Uuid,
        embedding: &[f32],
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<()> {
        self.ai_memory
            .insert_embedding(speaker_id, embedding, session_id, turn_id)
            .await?;
        debug!(%session_id, %turn_id, speaker_id = %speaker_id, "accumulated embedding into pool");
        Ok(())
    }

    async fn enroll_agent(
        &self,
        embedding: &[f32],
        label: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid> {
        let id = self.ai_memory.enroll_agent(label, embedding, session_id, turn_id).await?;
        info!(%session_id, %turn_id, speaker_id = %id, label, "enrolled agent speaker");
        Ok(id)
    }

    async fn enroll_user(
        &self,
        embedding: &[f32],
        label: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid> {
        let id = self.ai_memory.create_user_speaker(embedding, session_id, turn_id).await?;
        self.ai_memory.set_speaker_name(id, label, session_id, turn_id).await?;
        info!(%session_id, %turn_id, speaker_id = %id, label, "enrolled user speaker");
        Ok(id)
    }

    async fn set_label(
        &self,
        id: Uuid,
        label: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid> {
        let canonical_id = self.ai_memory.set_speaker_name(id, label, session_id, turn_id).await?;
        self.ai_memory
            .upsert_memory(
                canonical_id,
                "user_name",
                serde_json::Value::String(label.into()),
                "identity",
                session_id,
                turn_id,
            )
            .await?;
        if canonical_id != id {
            info!(%session_id, %turn_id, source = %id, canonical = %canonical_id, label, "speaker merged during set_label");
        } else {
            info!(%session_id, %turn_id, speaker_id = %canonical_id, label, "updated speaker label + stored user_name fact");
        }
        Ok(canonical_id)
    }
}

pub struct MockSpeakerMatcher {
    next_id: std::sync::Mutex<Uuid>,
}

impl MockSpeakerMatcher {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_id: std::sync::Mutex::new(Uuid::nil()),
        }
    }

    fn next_id(&self) -> Uuid {
        let mut id = self.next_id.lock().unwrap();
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
    async fn identify(
        &self,
        _embedding: &[f32],
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<SpeakerMatch> {
        debug!(%session_id, %turn_id, "mock speaker identify");
        Ok(SpeakerMatch {
            id: self.next_id(),
            role: SpeakerRole::User,
            label: None,
        })
    }

    async fn accumulate(
        &self,
        _speaker_id: Uuid,
        _embedding: &[f32],
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<()> {
        debug!(%session_id, %turn_id, "mock speaker accumulate");
        Ok(())
    }

    async fn enroll_agent(
        &self,
        _embedding: &[f32],
        _label: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid> {
        debug!(%session_id, %turn_id, "mock enroll_agent");
        Ok(self.next_id())
    }

    async fn enroll_user(
        &self,
        _embedding: &[f32],
        _label: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid> {
        debug!(%session_id, %turn_id, "mock enroll_user");
        Ok(self.next_id())
    }

    async fn set_label(
        &self,
        _id: Uuid,
        _label: &str,
        session_id: Uuid,
        turn_id: Uuid,
    ) -> anyhow::Result<Uuid> {
        debug!(%session_id, %turn_id, "mock set_label");
        Ok(_id)
    }
}
