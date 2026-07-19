use std::sync::Mutex;

use uuid::Uuid;

use super::{LabelOutcome, SpeakerMatch, SpeakerRole, VoiceIdentityClient};

/// A mock voice-identity client for dev mode: every identify returns a fresh
/// anonymous user speaker, enrollment and labeling echo back plausible ids.
pub struct MockVoiceIdentityClient {
    next_id: Mutex<Uuid>,
}

impl MockVoiceIdentityClient {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_id: Mutex::new(Uuid::nil()),
        }
    }

    fn next_id(&self) -> Uuid {
        let mut id = self.next_id.lock().unwrap();
        *id = Uuid::from_u128(id.as_u128() + 1);
        *id
    }
}

impl Default for MockVoiceIdentityClient {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl VoiceIdentityClient for MockVoiceIdentityClient {
    async fn identify(
        &self,
        _samples: &[i16],
        session_id: Uuid,
        turn_id: Uuid,
        current_speaker: Option<Uuid>,
    ) -> anyhow::Result<SpeakerMatch> {
        tracing::debug!(%session_id, %turn_id, "mock speaker identify");
        // Behave like the real service's continuity: keep the hinted speaker.
        Ok(SpeakerMatch {
            id: current_speaker.unwrap_or_else(|| self.next_id()),
            role: SpeakerRole::User,
            label: None,
            provisional: true,
            trusted: true,
            resolved_from: None,
        })
    }

    async fn enroll(
        &self,
        _role: SpeakerRole,
        _label: &str,
        _samples: &[i16],
    ) -> anyhow::Result<Uuid> {
        tracing::debug!("mock enroll");
        Ok(self.next_id())
    }

    async fn set_label(&self, id: Uuid, _label: &str) -> anyhow::Result<LabelOutcome> {
        tracing::debug!("mock set_label");
        Ok(LabelOutcome {
            canonical_id: id,
            merged: false,
            merged_from: None,
        })
    }

    async fn merge(&self, _source: Uuid, _target: Uuid) -> anyhow::Result<()> {
        tracing::debug!("mock merge");
        Ok(())
    }
}
