use uuid::Uuid;

use super::{
    EnrollResponse, IdentifyResponse, LabelOutcome, LabelResponse, SpeakerMatch, SpeakerRole,
    VoiceIdentityClient,
};
use crate::config::SpeakerIdConfig;

pub struct HttpVoiceIdentityClient {
    client: reqwest::Client,
    config: SpeakerIdConfig,
}

impl HttpVoiceIdentityClient {
    #[must_use]
    pub fn new(client: reqwest::Client, config: SpeakerIdConfig) -> Self {
        Self { client, config }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.config.url.trim_end_matches('/'))
    }

    fn samples_to_bytes(samples: &[i16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }

    async fn post_pcm(
        &self,
        url: &str,
        samples: &[i16],
        session_id: Uuid,
        turn_id: Uuid,
        current_speaker: Option<Uuid>,
    ) -> anyhow::Result<bytes::Bytes> {
        let pcm = Self::samples_to_bytes(samples);

        tracing::info!(
            %session_id, %turn_id,
            method = "POST",
            url = %url,
            body_size = pcm.len(),
            sample_count = samples.len(),
            "outgoing request"
        );

        let start = std::time::Instant::now();
        let mut request = self
            .client
            .post(url)
            .header("Content-Type", "audio/L16;rate=16000")
            .header("X-Session-ID", session_id.to_string())
            .header("X-Turn-ID", turn_id.to_string());
        if let Some(id) = current_speaker {
            request = request.header("X-Current-Speaker", id.to_string());
        }
        let response = request
            .body(pcm)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                %session_id, %turn_id,
                status = %status,
                duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("voice-identity returned {status}: {body}");
        }

        let body = response.bytes().await.unwrap_or_default();
        tracing::info!(
            %session_id, %turn_id,
            status = %status,
            duration_ms,
            body_size = body.len(),
            "outgoing response"
        );
        Ok(body)
    }
}

#[async_trait::async_trait]
impl VoiceIdentityClient for HttpVoiceIdentityClient {
    async fn identify(
        &self,
        samples: &[i16],
        session_id: Uuid,
        turn_id: Uuid,
        current_speaker: Option<Uuid>,
    ) -> anyhow::Result<SpeakerMatch> {
        let url = self.url("/identify");
        let body = self
            .post_pcm(&url, samples, session_id, turn_id, current_speaker)
            .await?;
        let resp: IdentifyResponse = serde_json::from_slice(&body)?;
        tracing::debug!(
            %session_id, %turn_id,
            speaker_id = %resp.speaker_id,
            ?resp.role,
            label = ?resp.label,
            verdict = %resp.verdict,
            provisional = resp.provisional,
            resolved_from = ?resp.resolved_from,
            "speaker identified"
        );
        Ok(SpeakerMatch {
            id: resp.speaker_id,
            role: resp.role,
            label: resp.label,
            provisional: resp.provisional,
            // Only a clean match or a genuinely new voice forms facts. A fold,
            // an ambiguous park, or a too-short "untrusted" verdict attributed
            // to the current speaker must not (an unknown verdict is treated as
            // untrusted — safer to drop a fact than to file it on the wrong
            // person).
            trusted: matches!(resp.verdict.as_str(), "matched" | "new"),
            resolved_from: resp.resolved_from,
        })
    }

    async fn enroll(
        &self,
        role: SpeakerRole,
        label: &str,
        samples: &[i16],
    ) -> anyhow::Result<Uuid> {
        let role_str = match role {
            SpeakerRole::User => "user",
            SpeakerRole::Agent => "agent",
        };
        let url = reqwest::Url::parse_with_params(
            &self.url("/enroll"),
            [("role", role_str), ("name", label)],
        )?;
        let nil = Uuid::nil();
        let body = self.post_pcm(url.as_str(), samples, nil, nil, None).await?;
        let resp: EnrollResponse = serde_json::from_slice(&body)?;
        Ok(resp.speaker_id)
    }

    async fn merge(&self, source: Uuid, target: Uuid) -> anyhow::Result<()> {
        let url = self.url(&format!("/speakers/{source}/merge-into/{target}"));
        tracing::info!(method = "POST", url = %url, "outgoing request");

        let start = std::time::Instant::now();
        let response = self
            .client
            .post(&url)
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                status = %status,
                duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("voice-identity merge returned {status}: {body}");
        }

        tracing::info!(status = %status, duration_ms, "outgoing response");
        Ok(())
    }

    async fn set_label(&self, id: Uuid, label: &str) -> anyhow::Result<LabelOutcome> {
        let url = self.url(&format!("/speakers/{id}/label"));
        tracing::info!(method = "PUT", url = %url, "outgoing request");

        let start = std::time::Instant::now();
        let response = self
            .client
            .put(&url)
            .json(&serde_json::json!({ "label": label }))
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms))
            .send()
            .await?;

        let status = response.status();
        let duration_ms = start.elapsed().as_millis();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                status = %status,
                duration_ms,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("voice-identity set_label returned {status}: {body}");
        }

        let body = response.bytes().await.unwrap_or_default();
        tracing::info!(status = %status, duration_ms, "outgoing response");

        let resp: LabelResponse = serde_json::from_slice(&body)?;
        Ok(LabelOutcome {
            canonical_id: resp.speaker_id,
            merged: resp.merged,
            merged_from: resp.merged_from,
        })
    }
}
