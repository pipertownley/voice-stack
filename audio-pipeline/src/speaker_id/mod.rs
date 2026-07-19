use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub mod http;
pub mod mock;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerRole {
    User,
    Agent,
}

/// The identity resolved for a segment of audio by the voice-identity service.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerMatch {
    pub id: Uuid,
    pub role: SpeakerRole,
    pub label: Option<String>,
    /// True while the service is not yet committed to who this is.
    pub provisional: bool,
    /// Whether this attribution is confident enough to form durable facts from.
    /// A clean match or a genuinely new voice is trusted; a near-miss fold, an
    /// ambiguous park, or a too-short utterance kept on the current speaker is
    /// not — those turns stay searchable but never crystallize a fact onto
    /// whoever happened to catch them. Derived from the service's verdict.
    pub trusted: bool,
    /// Set when the service just resolved a provisional participant into
    /// this (known) speaker; the caller must merge memories accordingly.
    pub resolved_from: Option<Uuid>,
}

/// Result of labeling a speaker; a name collision merges into an existing
/// speaker, whose id comes back as `canonical_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelOutcome {
    pub canonical_id: Uuid,
    pub merged: bool,
    pub merged_from: Option<Uuid>,
}

#[derive(Debug, Deserialize)]
pub struct IdentifyResponse {
    pub speaker_id: Uuid,
    pub role: SpeakerRole,
    pub label: Option<String>,
    pub verdict: String,
    pub provisional: bool,
    #[serde(default)]
    pub resolved_from: Option<Uuid>,
}

#[derive(Debug, Deserialize)]
struct EnrollResponse {
    speaker_id: Uuid,
}

#[derive(Debug, Deserialize)]
struct LabelResponse {
    speaker_id: Uuid,
    merged: bool,
    merged_from: Option<Uuid>,
}

/// Client for the voice-identity service: hand it audio, get back who is
/// speaking. The service owns embeddings, matching, thresholds, enrollment,
/// and merging; the pipeline keeps only session policy (stickiness,
/// agent-echo dropping).
#[async_trait::async_trait]
pub trait VoiceIdentityClient: Send + Sync {
    /// Identify the speaker of a segment of 16-bit/16kHz PCM audio.
    /// `current_speaker` is the session's continuity hint — who was just
    /// talking — which the service may use to fold a near-miss utterance
    /// into that speaker instead of minting a new provisional one.
    async fn identify(
        &self,
        samples: &[i16],
        session_id: Uuid,
        turn_id: Uuid,
        current_speaker: Option<Uuid>,
    ) -> anyhow::Result<SpeakerMatch>;

    /// Enroll a named speaker from a sample of their voice.
    async fn enroll(
        &self,
        role: SpeakerRole,
        label: &str,
        samples: &[i16],
    ) -> anyhow::Result<Uuid>;

    /// Name a speaker, merging into an existing speaker on name collision.
    async fn set_label(&self, id: Uuid, label: &str) -> anyhow::Result<LabelOutcome>;

    /// Fold an anonymous speaker into another: session continuity concluded
    /// they are the same person, so make that permanent (pool moves to
    /// `target`, `source` is deleted). No-op if source is already gone.
    async fn merge(&self, source: Uuid, target: Uuid) -> anyhow::Result<()>;
}
