use std::collections::VecDeque;

use bytes::BytesMut;
use futures::StreamExt;

use super::{AgentEventStream, AgentResponse, AgentStreamEvent, SegmentResult, UpstreamSender};
use crate::config::UpstreamConfig;

pub struct HttpUpstreamSender {
    client: reqwest::Client,
    config: UpstreamConfig,
}

impl HttpUpstreamSender {
    #[must_use]
    pub fn new(client: reqwest::Client, config: UpstreamConfig) -> Self {
        Self { client, config }
    }

    fn build_request(&self, result: &SegmentResult) -> reqwest::RequestBuilder {
        let mut request = self
            .client
            .post(&self.config.url)
            .json(result)
            .header("X-Session-ID", result.session_id.to_string())
            .header("X-Turn-ID", result.turn_id.to_string())
            .timeout(std::time::Duration::from_millis(self.config.timeout_ms));

        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }

        if let Some(profile_id) = &result.agent_profile_id {
            request = request.header("X-Agent-Profile", profile_id);
        }

        if let Some(thinking) = result.thinking_enabled_override {
            request = request.header("X-Thinking-Enabled", thinking.to_string());
        }

        if let Some(effort) = &result.reasoning_effort_override {
            request = request.header("X-Reasoning-Effort", effort);
        }

        request
    }
}

fn parse_final_body(body: &str) -> AgentStreamEvent {
    match serde_json::from_str::<AgentResponse>(body) {
        Ok(resp) => AgentStreamEvent::Final {
            text: resp.text,
            thinking: resp.thinking,
            tool_calls: resp.tool_calls,
        },
        Err(_) => AgentStreamEvent::Final {
            text: body.to_string(),
            thinking: None,
            tool_calls: None,
        },
    }
}

fn drain_lines(
    buf: &mut BytesMut,
    pending: &mut VecDeque<AgentStreamEvent>,
    session_id: uuid::Uuid,
    turn_id: uuid::Uuid,
) {
    while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
        let line = buf.split_to(pos + 1);
        let line = &line[..line.len() - 1];
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        match serde_json::from_slice::<AgentStreamEvent>(line) {
            Ok(event) => pending.push_back(event),
            Err(e) => tracing::warn!(
                %session_id, %turn_id,
                error = %e,
                line = %String::from_utf8_lossy(line),
                "skipping unparseable agent stream line"
            ),
        }
    }
}

struct NdjsonState {
    inner: std::pin::Pin<Box<dyn futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send>>,
    buf: BytesMut,
    pending: VecDeque<AgentStreamEvent>,
    done: bool,
    session_id: uuid::Uuid,
    turn_id: uuid::Uuid,
}

fn ndjson_event_stream(
    response: reqwest::Response,
    session_id: uuid::Uuid,
    turn_id: uuid::Uuid,
) -> AgentEventStream {
    let state = NdjsonState {
        inner: Box::pin(response.bytes_stream()),
        buf: BytesMut::new(),
        pending: VecDeque::new(),
        done: false,
        session_id,
        turn_id,
    };
    Box::pin(futures::stream::unfold(state, |mut st| async move {
        loop {
            if let Some(event) = st.pending.pop_front() {
                return Some((Ok(event), st));
            }
            if st.done {
                return None;
            }
            match st.inner.next().await {
                Some(Ok(chunk)) => {
                    st.buf.extend_from_slice(&chunk);
                    drain_lines(&mut st.buf, &mut st.pending, st.session_id, st.turn_id);
                }
                Some(Err(e)) => {
                    st.done = true;
                    return Some((Err(e.into()), st));
                }
                None => {
                    st.done = true;
                    if !st.buf.is_empty() {
                        // handle a final line without a trailing newline
                        st.buf.extend_from_slice(b"\n");
                        drain_lines(&mut st.buf, &mut st.pending, st.session_id, st.turn_id);
                    }
                }
            }
        }
    }))
}

#[async_trait::async_trait]
impl UpstreamSender for HttpUpstreamSender {
    async fn send(&self, result: SegmentResult) -> anyhow::Result<Option<AgentResponse>> {
        let session_id = result.session_id;
        let turn_id = result.turn_id;
        let request_body = serde_json::to_string(&result).unwrap_or_default();

        tracing::info!(
            %session_id, %turn_id,
            method = "POST",
            url = %self.config.url,
            body_size = request_body.len(),
            "outgoing request"
        );

        let start = std::time::Instant::now();
        let request = self.build_request(&result);

        let response = request.send().await?;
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
            anyhow::bail!("upstream returned {status}: {body}");
        }

        let body = response.text().await.unwrap_or_default();
        tracing::info!(
            %session_id, %turn_id,
            status = %status,
            duration_ms,
            body_size = body.len(),
            "outgoing response"
        );

        if body.is_empty() {
            return Ok(None);
        }

        match serde_json::from_str::<AgentResponse>(&body) {
            Ok(agent_resp) => {
                tracing::debug!(
                    %session_id, %turn_id,
                    response_text = %agent_resp.text,
                    "upstream agent response"
                );
                Ok(Some(agent_resp))
            }
            Err(_) => Ok(Some(AgentResponse {
                text: body,
                thinking: None,
                tool_calls: None,
            })),
        }
    }

    async fn send_stream(&self, result: SegmentResult) -> anyhow::Result<AgentEventStream> {
        let session_id = result.session_id;
        let turn_id = result.turn_id;

        let mut request = self.build_request(&result);
        if self.config.streaming {
            request = request.header("Accept", "application/x-ndjson");
        }

        tracing::info!(
            %session_id, %turn_id,
            method = "POST",
            url = %self.config.url,
            streaming = self.config.streaming,
            "outgoing request (stream)"
        );

        let response = request.send().await?;
        let status = response.status();

        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            tracing::warn!(
                %session_id, %turn_id,
                status = %status,
                response_body = %body,
                "outgoing response (error)"
            );
            anyhow::bail!("upstream returned {status}: {body}");
        }

        let is_ndjson = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("application/x-ndjson"));

        if !is_ndjson {
            // Non-streaming agent (or streaming disabled per profile): whole body is one AgentResponse.
            let body = response.text().await.unwrap_or_default();
            tracing::info!(
                %session_id, %turn_id,
                status = %status,
                body_size = body.len(),
                "outgoing response (non-stream fallback)"
            );
            let events: Vec<anyhow::Result<AgentStreamEvent>> = if body.is_empty() {
                vec![]
            } else {
                vec![Ok(parse_final_body(&body))]
            };
            return Ok(Box::pin(futures::stream::iter(events)));
        }

        Ok(ndjson_event_stream(response, session_id, turn_id))
    }
}
