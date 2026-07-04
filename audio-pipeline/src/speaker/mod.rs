use std::collections::HashMap;

use async_trait::async_trait;
use tokio::sync::Mutex;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::ai_memory::{AiMemoryClient, SpeakerRole};
use crate::config::SpeakerMatcherConfig;

#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerMatch {
    pub id: Uuid,
    pub role: SpeakerRole,
    pub label: Option<String>,
    pub embedding: Option<Vec<f32>>,
}

#[async_trait]
pub trait SpeakerMatcher: Send + Sync {
    async fn identify(&self, embedding: &[f32]) -> anyhow::Result<SpeakerMatch>;

    async fn accumulate(
        &self,
        speaker_id: Uuid,
        role: SpeakerRole,
        label: Option<String>,
        embedding: &[f32],
        old_embedding: Option<&[f32]>,
    ) -> anyhow::Result<()>;

    async fn enroll_agent(&self, embedding: &[f32], label: &str) -> anyhow::Result<Uuid>;

    async fn enroll_user(&self, embedding: &[f32], label: &str) -> anyhow::Result<Uuid>;

    async fn set_label(&self, id: Uuid, label: &str) -> anyhow::Result<()>;

    async fn purge_embeddings(
        &self,
        pool_min_size: usize,
        pool_window_days: u32,
    ) -> anyhow::Result<()>;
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
            let first = cache.keys().next().copied();
            if let Some(key) = first {
                cache.remove(&key);
            }
        }
        cache.insert(speaker.id, speaker);
    }

    const STORE: &str = "voice_profiles";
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
                embedding: best.embedding.clone(),
            };
            self.cache(matched.clone()).await;
            return Ok(matched);
        }

        let id = self
            .ai_memory
            .insert_profile(embedding.to_vec(), SpeakerRole::User, None)
            .await?;
        info!(speaker_id = %id, "enrolled new user speaker");

        let matched = SpeakerMatch {
            id,
            role: SpeakerRole::User,
            label: None,
            embedding: Some(embedding.to_vec()),
        };
        self.cache(matched.clone()).await;
        Ok(matched)
    }

    async fn accumulate(
        &self,
        speaker_id: Uuid,
        role: SpeakerRole,
        label: Option<String>,
        embedding: &[f32],
        old_embedding: Option<&[f32]>,
    ) -> anyhow::Result<()> {
        let data = serde_json::to_value(crate::ai_memory::ProfileData { label, role })?;

        let result = if let Some(old) = old_embedding {
            let averaged: Vec<f32> = old
                .iter()
                .zip(embedding.iter())
                .map(|(a, b)| (a + b) / 2.0)
                .collect();
            self.ai_memory
                .update_embedding(speaker_id, data, averaged)
                .await
        } else {
            match self.ai_memory.get_item(Self::STORE, speaker_id).await {
                Ok(Some(item)) => {
                    if let Some(old_emb) = item.embedding {
                        let averaged: Vec<f32> = old_emb
                            .iter()
                            .zip(embedding.iter())
                            .map(|(a, b)| (a + b) / 2.0)
                            .collect();
                        self.ai_memory
                            .update_embedding(speaker_id, data, averaged)
                            .await
                    } else {
                        self.ai_memory
                            .update_embedding(speaker_id, data, embedding.to_vec())
                            .await
                    }
                }
                _ => {
                    warn!(speaker_id = %speaker_id, "accumulate: profile not found, skipping");
                    return Ok(());
                }
            }
        };

        match result {
            Ok(()) => debug!(speaker_id = %speaker_id, "accumulated embedding"),
            Err(e) => warn!(speaker_id = %speaker_id, error = %e, "accumulate failed"),
        }
        Ok(())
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

    async fn purge_embeddings(
        &self,
        pool_min_size: usize,
        pool_window_days: u32,
    ) -> anyhow::Result<()> {
        let items = self.ai_memory.list_items(Self::STORE).await?;
        if items.is_empty() {
            return Ok(());
        }

        let window = chrono::Duration::days(pool_window_days as i64);
        let now = chrono::Utc::now();
        let cutoff = now - window;

        let mut groups: HashMap<
            (SpeakerRole, Option<String>),
            Vec<(Uuid, chrono::DateTime<chrono::Utc>)>,
        > = HashMap::new();

        for item in &items {
            if item.data.role == SpeakerRole::Agent {
                continue;
            }
            let key = (item.data.role, item.data.label.clone());
            groups
                .entry(key)
                .or_default()
                .push((item.id, item.created_at));
        }

        let mut deleted = 0usize;
        for ((_role, label), mut entries) in groups {
            entries.sort_by_key(|b| std::cmp::Reverse(b.1));

            let in_window = entries.iter().filter(|(_, ts)| *ts >= cutoff).count();
            let keep_count = in_window.max(pool_min_size);

            let label_display = label.as_deref().unwrap_or("unnamed");
            for (id, ts) in entries.iter().skip(keep_count) {
                match self.ai_memory.delete_item(Self::STORE, *id).await {
                    Ok(()) => {
                        debug!(
                            speaker_id = %id,
                            label = label_display,
                            age_days = (now - *ts).num_days(),
                            "purged old embedding"
                        );
                        deleted += 1;
                    }
                    Err(e) => warn!(speaker_id = %id, error = %e, "failed to purge embedding"),
                }
            }
        }

        if deleted > 0 {
            info!(deleted, "purged old embeddings");
        }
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
            embedding: None,
        })
    }

    async fn accumulate(
        &self,
        _speaker_id: Uuid,
        _role: SpeakerRole,
        _label: Option<String>,
        _embedding: &[f32],
        _old_embedding: Option<&[f32]>,
    ) -> anyhow::Result<()> {
        Ok(())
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

    async fn purge_embeddings(
        &self,
        _pool_min_size: usize,
        _pool_window_days: u32,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}
