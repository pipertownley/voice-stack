use serde::Deserialize;

/// Subset of the agent-service profile returned by `GET /profiles/{id}`.
#[derive(Debug, Clone, Deserialize)]
pub struct AgentProfile {
    pub id: String,
    pub name: String,
    pub description: String,
    pub prompt: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub allowed_tools: Option<Vec<String>>,
}

/// Fetch an agent profile from the agent service.
///
/// Returns `None` when no `agent_id` is supplied (the pipeline lets the agent
/// service fall back to its default profile).
///
/// # Errors
///
/// Returns an error if the HTTP request fails, the server returns a non-2xx
/// status, or the response body cannot be deserialized.
pub async fn fetch_profile(
    client: &reqwest::Client,
    agent_url: &str,
    agent_id: Option<&str>,
) -> anyhow::Result<Option<AgentProfile>> {
    let Some(agent_id) = agent_id else {
        return Ok(None);
    };

    let url = format!("{}/profiles/{}", agent_url.trim_end_matches('/'), agent_id);
    let response = client
        .get(&url)
        .timeout(std::time::Duration::from_secs(5))
        .send()
        .await?;

    let status = response.status();
    if !status.is_success() {
        anyhow::bail!("agent service returned {status} for profile {agent_id}");
    }

    let profile: AgentProfile = response.json().await?;
    Ok(Some(profile))
}
