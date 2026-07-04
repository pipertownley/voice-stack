use axum::http::request::Parts;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use axum::extract::FromRequestParts;
use serde::Serialize;

/// Represents an authenticated agent's identity.
/// Currently read from the `X-Agent-Id` header.
/// When API key auth is added later, this will be extracted from
/// request extensions set by auth middleware — handlers won't change.
#[derive(Debug, Clone)]
pub struct AgentId(pub String);

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

impl IntoResponse for AgentIdRejection {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            AgentIdRejection::Missing => (StatusCode::UNAUTHORIZED, "missing X-Agent-Id header".into()),
            AgentIdRejection::Empty => (StatusCode::UNAUTHORIZED, "X-Agent-Id cannot be empty".into()),
        };
        (status, Json(ErrorResponse { error: message })).into_response()
    }
}

pub enum AgentIdRejection {
    Missing,
    Empty,
}

impl<S> FromRequestParts<S> for AgentId
where
    S: Send + Sync,
{
    type Rejection = AgentIdRejection;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        let agent_id = parts
            .headers
            .get("x-agent-id")
            .and_then(|v| v.to_str().ok())
            .map(std::string::ToString::to_string)
            .ok_or(AgentIdRejection::Missing)?;

        if agent_id.is_empty() {
            return Err(AgentIdRejection::Empty);
        }

        Ok(AgentId(agent_id))
    }
}
