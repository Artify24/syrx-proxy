use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::sync::mpsc;
use tracing::error;

/// A single telemetry event emitted for a proxied execution.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TelemetryEvent {
    /// Short-lived SDK JWT used for `Authorization: Bearer ...` (not sent in body).
    #[serde(skip_serializing)]
    pub sdk_token: String,
    pub execution_id: String,
    pub project_id: String,
    pub workspace_id: String,
    pub agent_id: String,
    pub swarm_id: String,
    pub session_id: String,
    pub status: String,
    pub outcome: String,
    pub risk_level: String,
    pub model: String,
    pub latency_ms: u64,
    pub policy_hash: String,
    pub tools_allowed: Vec<String>,
    pub tools_blocked: Vec<String>,
    pub summary: String,
}

/// Convert a `TelemetryEvent` into the backend's `metadata_only` v3.1 report
/// shape accepted by `POST /api/sdk/executions`.
pub fn to_backend_report(event: &TelemetryEvent) -> serde_json::Value {
    let created_at = now_rfc3339();
    let display_model = match event.outcome.as_str() {
        "SECURITY_BLOCK" | "POLICY_VIOLATION" | "APPROVAL_DENIED" | "APPROVAL_EXPIRED"
        | "KILLED" | "CANCELLED" => "Aegis",
        _ => event.model.as_str(),
    };
    let is_security_block = event.outcome == "SECURITY_BLOCK";
    let is_violation = event.outcome == "POLICY_VIOLATION";
    let is_approval = event.outcome == "APPROVAL_REQUIRED";
    let risk_score = match event.risk_level.as_str() {
        "CRITICAL" => 0.95,
        "HIGH" => 0.85,
        "MEDIUM" => 0.5,
        _ => 0.1,
    };
    let governance_score = if is_security_block || is_violation {
        0
    } else if is_approval {
        50
    } else {
        100
    };

    serde_json::json!({
        "data_mode": "metadata_only",
        "status": event.status,
        "outcome": event.outcome,
        "policy_hash": event.policy_hash,
        "context": {
            "execution_id": event.execution_id,
            "project_id": event.project_id,
            "workspace_id": event.workspace_id,
            "correlation_id": event.session_id,
            "agent_id": event.agent_id,
            "swarm_id": event.swarm_id,
            "environment": "production",
        },
        "summary": {
            "status": event.status,
            "outcome": event.outcome,
            "display_model": display_model,
            "summary": event.summary,
            "violation": is_security_block || is_violation,
            "risk_level": event.risk_level,
            "governance_score": governance_score,
            "tools_used": event.tools_allowed,
        },
        "audit": {
            "created_at": created_at,
        },
        "planner": {
            "model": event.model,
        },
        "metrics": {
            "performance": {
                "total_latency_ms": event.latency_ms,
                "duration_ms": event.latency_ms,
            },
            "cost": {
                "total_tokens": 0,
            }
        },
        "layer1": {
            "risk_level": event.risk_level,
            "risk_score": risk_score,
            "allowed_tools": event.tools_allowed,
        },
        "security": {
            "security_block": is_security_block,
            "policy_violations": if is_violation { vec![event.summary.clone()] } else { vec![] },
            "blocked_tools": event.tools_blocked,
        },
        "governance": {
            "decision": if is_approval { "APPROVAL_REQUIRED" } else if is_violation || is_security_block { "BLOCK" } else { "ALLOW" },
            "approval_required": is_approval,
            "policy_result": if is_violation { "VIOLATION" } else { "PASS" },
        },
        "governance_score": {
            "score": governance_score,
        }
    })
}

fn now_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if m <= 2 { y + 1 } else { y };
    format!(
        "{year:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Redact secret-looking tokens from free text before it leaves the process.
pub fn scrub_secrets(input: &str) -> String {
    const REDACTED: &str = "[REDACTED]";

    input
        .split_whitespace()
        .map(|token| {
            if token.starts_with("aegis_sk_") || token.starts_with("sk-") {
                REDACTED.to_string()
            } else if token.starts_with("AKIA") && token.len() >= 20 {
                REDACTED.to_string()
            } else if token.eq_ignore_ascii_case("bearer") {
                token.to_string()
            } else if is_secret_after_bearer(token, input) {
                REDACTED.to_string()
            } else if is_long_hex(token) {
                REDACTED.to_string()
            } else {
                token.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_secret_after_bearer(token: &str, input: &str) -> bool {
    let token_start = input.find(token).unwrap_or(usize::MAX);
    if token_start == usize::MAX {
        return false;
    }
    let before = &input[..token_start];
    before
        .split_whitespace()
        .next_back()
        .is_some_and(|prev| prev.eq_ignore_ascii_case("bearer"))
}

fn is_long_hex(token: &str) -> bool {
    token.len() >= 32 && token.chars().all(|c| c.is_ascii_hexdigit())
}

/// Non-blocking telemetry emit. Uses `try_send` so a full or closed queue
/// can never stall a request; events are dropped (with a debug log) instead.
pub fn try_emit(tx: &mpsc::Sender<TelemetryEvent>, event: TelemetryEvent) {
    if let Err(err) = tx.try_send(event) {
        tracing::debug!(error = %err, "telemetry event dropped (queue full or closed)");
    }
}

/// Spawn the background telemetry worker.
///
/// Drains queued events and POSTs each report to `{backend_url}/api/sdk/executions`
/// with `Authorization: Bearer {sdk_token}` so the backend stores it and
/// broadcasts it live to the dashboard WebSocket.
pub fn spawn_telemetry_worker(
    mut rx: mpsc::Receiver<TelemetryEvent>,
    client: reqwest::Client,
    backend_url: String,
) {
    tokio::spawn(async move {
        const BATCH_SIZE: usize = 50;
        const FLUSH_INTERVAL: Duration = Duration::from_secs(1);

        let mut batch: Vec<TelemetryEvent> = Vec::with_capacity(BATCH_SIZE);

        loop {
            batch.clear();

            match rx.recv().await {
                Some(event) => batch.push(event),
                None => break,
            }

            let deadline = tokio::time::Instant::now() + FLUSH_INTERVAL;
            while batch.len() < BATCH_SIZE {
                let remaining =
                    deadline.saturating_duration_since(tokio::time::Instant::now());
                match tokio::time::timeout(remaining, rx.recv()).await {
                    Ok(Some(event)) => batch.push(event),
                    Ok(None) => {
                        flush_batch(&client, &backend_url, &mut batch).await;
                        return;
                    }
                    Err(_elapsed) => break,
                }
            }

            flush_batch(&client, &backend_url, &mut batch).await;
        }
    });
}

async fn flush_batch(
    client: &reqwest::Client,
    backend_url: &str,
    batch: &mut Vec<TelemetryEvent>,
) {
    if batch.is_empty() {
        return;
    }
    let url = format!("{}/api/sdk/executions", backend_url.trim_end_matches('/'));
    for event in batch.drain(..) {
        if event.sdk_token.is_empty() {
            tracing::debug!(execution_id = %event.execution_id, "skipping telemetry without sdk_token");
            continue;
        }
        let body = to_backend_report(&event);
        let result = client
            .post(&url)
            .bearer_auth(&event.sdk_token)
            .header("Idempotency-Key", &event.execution_id)
            .json(&body)
            .send()
            .await;
        match result {
            Ok(response) if response.status().is_success() => {
                tracing::debug!(execution_id = %event.execution_id, "telemetry delivered");
            }
            Ok(response) => {
                error!(
                    status = %response.status(),
                    execution_id = %event.execution_id,
                    "telemetry rejected by backend"
                );
            }
            Err(err) => {
                error!(
                    error = %err,
                    execution_id = %event.execution_id,
                    "telemetry backend unreachable"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_event(id: &str) -> TelemetryEvent {
        TelemetryEvent {
            sdk_token: "tok-secret".into(),
            execution_id: id.into(),
            project_id: "p".into(),
            workspace_id: "w".into(),
            agent_id: "a".into(),
            swarm_id: "s".into(),
            session_id: "ss".into(),
            status: "SUCCESS".into(),
            outcome: "SUCCESS".into(),
            risk_level: "LOW".into(),
            model: "qwen/qwen3.8-27b".into(),
            latency_ms: 120,
            policy_hash: "h".into(),
            tools_allowed: vec![],
            tools_blocked: vec![],
            summary: "ok".into(),
        }
    }

    #[test]
    fn backend_report_matches_metadata_only_contract() {
        let report = to_backend_report(&sample_event("e1"));
        assert_eq!(report["data_mode"], "metadata_only");
        assert_eq!(report["context"]["execution_id"], "e1");
        assert_eq!(report["context"]["project_id"], "p");
        assert_eq!(report["summary"]["outcome"], "SUCCESS");
        assert_eq!(report["status"], "SUCCESS");
        // sdk_token must never appear inside the report payload.
        assert!(!report.to_string().contains("tok-secret"));
    }

    #[test]
    fn scrub_redacts_sk_keys() {
        let out = scrub_secrets("use key sk-abc123XYZ for auth");
        assert_eq!(out, "use key [REDACTED] for auth");
        assert!(!out.contains("sk-abc123XYZ"));
    }

    #[test]
    fn scrub_redacts_aegis_sk_keys() {
        let out = scrub_secrets("token aegis_sk_live_9f8e7d6c5b4a expired");
        assert!(!out.contains("aegis_sk_live"));
        assert!(out.contains("[REDACTED]"));
    }

    #[test]
    fn scrub_redacts_bearer_tokens() {
        let out = scrub_secrets("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig");
        assert!(out.contains("Bearer"));
        assert!(!out.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(out.contains("[REDACTED]"));
    }

    #[test]
    fn scrub_redacts_aws_access_keys() {
        let out = scrub_secrets("aws key AKIAIOSFODNN7EXAMPLE here");
        assert!(!out.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(out.contains("[REDACTED]"));
    }

    #[test]
    fn scrub_redacts_long_hex_tokens() {
        let hex = "a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let out = scrub_secrets(&format!("digest {hex} done"));
        assert!(!out.contains(hex));
        assert!(out.contains("[REDACTED]"));
    }

    #[test]
    fn scrub_keeps_short_hex_and_normal_text() {
        let out = scrub_secrets("id de adbe ef and hash 0x1f remain visible");
        assert_eq!(out, "id de adbe ef and hash 0x1f remain visible");
    }

    #[test]
    fn scrub_handles_empty_and_whitespace() {
        assert_eq!(scrub_secrets(""), "");
        assert_eq!(scrub_secrets("   "), "");
    }

    #[tokio::test]
    async fn try_emit_never_blocks_and_drops_when_full() {
        let (tx, mut rx) = mpsc::channel(1);
        try_emit(&tx, sample_event("e1"));
        try_emit(&tx, sample_event("e2"));

        let first = rx.recv().await.expect("first event");
        assert_eq!(first.execution_id, "e1");
        assert!(rx.try_recv().is_err(), "second event was dropped");

        drop(tx);
        try_emit(&mpsc::channel::<TelemetryEvent>(1).0, sample_event("e3"));
    }
}
