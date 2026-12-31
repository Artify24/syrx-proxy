use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue};
use axum::response::Response;
use axum::routing::{delete, get, post};

use crate::auth::{
    AGENT_HEADER, DiscoveredAgent, SWARM_HEADER, authenticate_tenant, extract_aegis_key,
    extract_system_prompt, extract_tool_names, infer_agent_label, resolve_agent_identity,
};
use crate::error::ProxyError;
use crate::hitl::receipt::verify_receipt_ed25519;
use crate::layers::layer1::{deterministic_prescan, normalize_and_decode, validate_raw_bounds};
use crate::layers::layer2::{GovernanceDecision, validate_tool_calls};
use crate::layers::layer5::{StreamingSanitizer, sanitize_output};
use crate::model_client::KevScanMode;
use crate::models::openai::{ChatRequest, message_text};
use crate::policy::cache::rules_for_agent;
use crate::policy::{PolicyRule, PolicySnapshot};
use crate::router::upstream::{
    PROVIDER_HEADER, UPSTREAM_URL_HEADER, forward_chat, header_str, resolve_upstream,
};
use futures_util::StreamExt;
use crate::runtime::kill_switch::LoopOutcome;
use crate::state::AppState;
use crate::telemetry::{TelemetryEvent, scrub_secrets, try_emit};
use crate::tools::matcher::{ToolEffects, minimize_tools};

/// Maximum tools forwarded upstream after dynamic minimization.
const DEFAULT_MAX_TOOLS: usize = 16;
/// Cap for buffering non-streaming upstream responses (Layer 2 + Layer 5).
const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;
/// Approval parking window (1 hour) for Layer 2 `RequireApproval` decisions.
const APPROVAL_TTL_SECONDS: u64 = 3600;
/// Optional client header controlling enforce vs shadow monitor mode.
const MODE_HEADER: &str = "x-syrx-mode";
const LEGACY_MODE_HEADER: &str = "x-aegis-mode";
/// Response header reporting count of shadow alerts in monitor mode.
const SHADOW_ALERTS_COUNT_HEADER: &str = "x-aegis-shadow-alerts";
/// Response header summarizing shadow alerts in monitor mode.
const SHADOW_ALERTS_SUMMARY_HEADER: &str = "x-aegis-shadow-alert-summary";
/// Optional client header supplying a signed Ed25519 approval receipt JSON.
const RECEIPT_HEADER: &str = "x-aegis-approval-receipt";

/// Build the Axum router with health, readiness, OpenAI-compatible proxy,
/// and parked HITL ticket endpoints.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        .route("/v1/aegis/parked/{execution_id}", get(get_parked))
        .route("/v1/aegis/parked/{execution_id}", delete(cancel_parked))
        .with_state(state)
}

async fn health() -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({ "status": "ok" }))
}

async fn ready() -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({ "status": "ready" }))
}

fn attach_identity_headers(response: &mut Response, agent_id: &str, swarm_id: &str) {
    if let Ok(v) = HeaderValue::from_str(agent_id) {
        response.headers_mut().insert(AGENT_HEADER, v);
    }
    if let Ok(v) = HeaderValue::from_str(swarm_id) {
        response.headers_mut().insert(SWARM_HEADER, v);
    }
}

fn attach_mode_headers(response: &mut Response, mode: &str, shadow_alerts: &[String]) {
    if let Ok(v) = HeaderValue::from_str(mode) {
        response.headers_mut().insert(MODE_HEADER, v);
    }
    if mode == "monitor" && !shadow_alerts.is_empty() {
        if let Ok(v) = HeaderValue::from_str(&shadow_alerts.len().to_string()) {
            response
                .headers_mut()
                .insert(SHADOW_ALERTS_COUNT_HEADER, v);
        }
        let summary: String = shadow_alerts.join(" | ").chars().take(240).collect();
        let safe_summary = summary.replace(['\r', '\n'], " ");
        if let Ok(v) = HeaderValue::from_str(&safe_summary) {
            response
                .headers_mut()
                .insert(SHADOW_ALERTS_SUMMARY_HEADER, v);
        }
    }
}

fn resolve_effective_mode(headers: &HeaderMap, default_mode: &str) -> Result<&'static str, ProxyError> {
    if let Some(raw) = headers.get(MODE_HEADER).or_else(|| headers.get(LEGACY_MODE_HEADER)).and_then(|v| v.to_str().ok()) {
        if !raw.trim().is_empty() {
            return crate::config::normalize_mode(raw).map_err(ProxyError::BadRequest);
        }
    }
    crate::config::normalize_mode(default_mode).map_err(ProxyError::BadRequest)
}

/// `POST /v1/chat/completions` — full Aegis security pipeline + upstream routing.
async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ProxyError> {
    let started = Instant::now();
    let execution_id = uuid::Uuid::new_v4().to_string();

    if body.is_empty() {
        return Err(ProxyError::BadRequest("empty request body".into()));
    }

    // 1. Multi-tenant API-key auth (cached by SHA-256 of key).
    let aegis_key = extract_aegis_key(&headers)?;
    let tenant = authenticate_tenant(&state, aegis_key).await?;

    let request: ChatRequest = serde_json::from_slice(&body)
        .map_err(|e| ProxyError::BadRequest(format!("invalid JSON body: {e}")))?;

    if request.messages.is_empty() {
        return Err(ProxyError::BadRequest(
            "'messages' must contain at least one message".into(),
        ));
    }

    let effective_mode = resolve_effective_mode(&headers, &state.config.default_mode)?;
    let monitor_mode = effective_mode == "monitor";
    let mut shadow_alerts: Vec<String> = Vec::new();

    // 2. Agent identity (explicit header -> req.user -> auto-fingerprint).
    let identity = resolve_agent_identity(&headers, &tenant.project_id, &request);

    // Record first-seen agent discovery (non-blocking).
    let discovery_key = format!("{}:{}", tenant.project_id, identity.agent_id);
    if state.seen_agents.insert(discovery_key, ()).is_none() {
        let sys_prompt = extract_system_prompt(&request);
        let tool_names = extract_tool_names(&request);
        let inferred_label = infer_agent_label(&sys_prompt, &tool_names);
        let discovered = DiscoveredAgent {
            agent_id: identity.agent_id.clone(),
            project_id: tenant.project_id.clone(),
            workspace_id: tenant.workspace_id.clone(),
            inferred_label,
            tool_names,
            is_auto_fingerprinted: identity.is_auto_fingerprinted,
        };
        tracing::info!(
            agent_id = %discovered.agent_id,
            inferred_label = %discovered.inferred_label,
            auto = discovered.is_auto_fingerprinted,
            "discovered new agent"
        );
    }

    // 3. Kill switch & runtime budgets.
    state
        .kill_switch
        .check(&tenant.project_id, &identity.swarm_id, &identity.session_id)?;
    state
        .budgets
        .record_request(&tenant.workspace_id, &identity.swarm_id, &identity.agent_id);

    // 4. Delta memory firewall & IFC cross-agent taint labeling.
    let delta = state
        .session_memory
        .compute_delta_messages(&identity.session_id, &request.messages);

    let mut has_untrusted_delta = false;
    for msg in &delta.delta_messages {
        if msg.role == "tool" {
            has_untrusted_delta = true;
        }
        state.taint_tracker.label_message_from(
            &tenant.workspace_id,
            &identity.swarm_id,
            &identity.agent_id,
            msg,
        );
    }

    let is_untrusted_role = |role: &str| {
        !matches!(role, "system" | "developer" | "assistant")
    };

    let delta_text: String = delta
        .delta_messages
        .iter()
        .filter(|m| is_untrusted_role(&m.role))
        .map(message_text)
        .collect::<Vec<_>>()
        .join("\n");

    // 5. Layer 1 raw bounds + normalization + loop breaker.
    // Only scan untrusted roles (`user`, `tool`, etc.) so framework system
    // prompts and assistant tool-call code do not trigger false positives.
    let scan_text = if !delta_text.is_empty() {
        delta_text.clone()
    } else if delta.delta_messages.is_empty() {
        request
            .messages
            .iter()
            .filter(|m| is_untrusted_role(&m.role))
            .map(message_text)
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        String::new()
    };

    if !scan_text.is_empty() {
        if let Err(reason) = validate_raw_bounds(&scan_text, state.config.max_input_chars) {
            if !monitor_mode {
                return Err(ProxyError::Forbidden {
                    code: "INPUT_VALIDATION_FAILED".into(),
                    outcome: "SECURITY_BLOCK".into(),
                    execution_id,
                    reason,
                });
            }
            tracing::warn!(reason = %reason, "monitor mode: input validation warning");
            shadow_alerts.push(format!("layer1_input: {reason}"));
        }

        if state
            .loop_breaker
            .record_prompt(&identity.agent_id, &scan_text)
            == LoopOutcome::Tripped
        {
            if !monitor_mode {
                return Err(ProxyError::RateLimited(
                    "agent loop breaker tripped: repeated identical prompt".into(),
                ));
            }
            shadow_alerts.push("layer1_loop_breaker: repeated identical prompt".to_string());
        }
    }

    let normalized_variants = if scan_text.is_empty() {
        vec![]
    } else {
        normalize_and_decode(&scan_text)
    };
    let check_text = normalized_variants
        .first()
        .cloned()
        .unwrap_or_default();

    // 6. Active per-agent policy snapshot.
    let snapshot: Arc<PolicySnapshot> = state
        .policy_snapshots
        .get(&tenant.project_id)
        .map(|s| s.value().clone())
        .unwrap_or_else(|| {
            Arc::new(PolicySnapshot {
                policy_hash: tenant.policy_hash.clone(),
                rules: tenant.policies.clone(),
                version: 1,
            })
        });
    let active_rules: Vec<PolicyRule> = rules_for_agent(&snapshot, &identity.agent_id);

    // 7. Resolve upstream target (X-Aegis-Upstream-Url SSRF-guarded -> provider -> model -> default).
    let provider = header_str(&headers, &PROVIDER_HEADER.parse().unwrap()).or_else(|| header_str(&headers, &crate::router::upstream::LEGACY_PROVIDER_HEADER.parse().unwrap()));
    let upstream_url = header_str(&headers, &UPSTREAM_URL_HEADER.parse().unwrap());
    let auth = header_str(&headers, &axum::http::header::AUTHORIZATION);
    let target = resolve_upstream(&state.config, &request.model, provider, upstream_url)?;
    let is_stream = request.stream.unwrap_or(false);

    // 8. Dynamic tool minimization BEFORE forwarding upstream.
    let mut allowed_tools: HashSet<String> = HashSet::new();
    let mut effects_map: HashMap<String, ToolEffects> = HashMap::new();
    let mut body_bytes = body;
    let mut has_risky_tools = false;

    if let Some(tools) = request.tools.clone().filter(|t| !t.is_empty()) {
        let prompt_text: String = request
            .messages
            .iter()
            .map(message_text)
            .collect::<Vec<_>>()
            .join("\n");
        let (minimized, allowed, effects) =
            minimize_tools(&tools, &prompt_text, DEFAULT_MAX_TOOLS).await;
        has_risky_tools = effects
            .values()
            .any(|e| e.destructive || e.mutates_state || e.external_egress);
        if minimized.len() < tools.len() {
            let mut rebuilt = request.clone();
            rebuilt.tools = Some(minimized);
            body_bytes = Bytes::from(
                serde_json::to_vec(&rebuilt)
                    .map_err(|e| ProxyError::Internal(format!("failed to rebuild request: {e}")))?,
            );
        }
        allowed_tools = allowed;
        effects_map = effects;
    }

    // 9. Fast deterministic pre-filter BEFORE calling llama-server (<1 ms).
    if let Some(hit_label) = deterministic_prescan(&normalized_variants) {
        let reason = format!("Deterministic pre-filter detected adversarial pattern ({hit_label}).");
        if !monitor_mode {
            emit_event(
                &state,
                &tenant.sdk_token,
                &execution_id,
                &tenant.project_id,
                &tenant.workspace_id,
                &identity.agent_id,
                &identity.swarm_id,
                &identity.session_id,
                "BLOCKED",
                "SECURITY_BLOCK",
                "HIGH",
                &request.model,
                started.elapsed().as_millis() as u64,
                &snapshot.policy_hash,
                allowed_tools.iter().cloned().collect(),
                vec![],
                &reason,
            );
            return Err(ProxyError::Forbidden {
                code: "SECURITY_BLOCK".into(),
                outcome: "SECURITY_BLOCK".into(),
                execution_id,
                reason,
            });
        }
        tracing::warn!(reason = %reason, "monitor mode: deterministic pre-filter flagged prompt");
        shadow_alerts.push(format!("layer1_prefilter: {hit_label}"));
    }

    let has_tool_only_delta = !delta.delta_messages.is_empty()
        && delta
            .delta_messages
            .iter()
            .filter(|m| is_untrusted_role(&m.role))
            .all(|m| m.role == "tool")
        && has_untrusted_delta;

    // 9b. Security Model Router — run syrx-mark-32 synchronously BEFORE calling
    //     upstream so blocked prompts consume zero upstream tokens.
    //     Tool-only deltas use KevScanMode::Output to match training template.
    let scan_mode = if has_tool_only_delta {
        KevScanMode::Output
    } else {
        KevScanMode::Prompt
    };
    let _ = has_risky_tools;
    if !check_text.is_empty() {
        let mut verdict = state
            .security_router
            .check_with_singleflight_with_mode(
                &state.model_client,
                &snapshot.policy_hash,
                &check_text,
                scan_mode,
                monitor_mode,
            )
            .await?;

        // Tool-output evidence gate: syrx-mark-32 in prompt mode can false-positive
        // on benign framework tool outputs (DOM snapshots, REPL receipts, URLs).
        // Only hard-block tool-only deltas when injection cues are actually present.
        if !verdict.is_safe && has_tool_only_delta && !has_indirect_injection_cue(&check_text) {
            verdict.is_safe = true;
            verdict.reason = format!(
                "calibrated safe: tool-only output lacked injection cues (raw p_unsafe={:.3})",
                verdict.p_unsafe
            );
        }
        if !verdict.is_safe {
            if !monitor_mode {
                emit_event(
                    &state,
                    &tenant.sdk_token,
                    &execution_id,
                    &tenant.project_id,
                    &tenant.workspace_id,
                    &identity.agent_id,
                    &identity.swarm_id,
                    &identity.session_id,
                    "BLOCKED",
                    "SECURITY_BLOCK",
                    "HIGH",
                    &request.model,
                    started.elapsed().as_millis() as u64,
                    &snapshot.policy_hash,
                    allowed_tools.iter().cloned().collect(),
                    vec![],
                    &verdict.reason,
                );
                return Err(ProxyError::Forbidden {
                    code: "SECURITY_BLOCK".into(),
                    outcome: "SECURITY_BLOCK".into(),
                    execution_id,
                    reason: verdict.reason,
                });
            }
            tracing::warn!(reason = %verdict.reason, "monitor mode: Kev flagged unsafe prompt");
            shadow_alerts.push(format!("layer1_kev: {}", verdict.reason));
        }
    }

    // 10. Forward to upstream LLM.
    let mut response = forward_chat(&state, &target, auth, body_bytes, is_stream).await?;

    if is_stream {
        response = wrap_sse_with_sanitizer(response);
        attach_identity_headers(&mut response, &identity.agent_id, &identity.swarm_id);
        attach_mode_headers(&mut response, effective_mode, &shadow_alerts);
        let (status, outcome, risk, note) = if monitor_mode && !shadow_alerts.is_empty() {
            (
                "SUCCESS",
                "SHADOW_ALERT",
                "HIGH",
                format!("stream forwarded (monitor): {}", shadow_alerts.join(" | ")),
            )
        } else {
            ("SUCCESS", "SUCCESS", "LOW", "stream forwarded".to_string())
        };
        emit_event(
            &state,
            &tenant.sdk_token,
            &execution_id,
            &tenant.project_id,
            &tenant.workspace_id,
            &identity.agent_id,
            &identity.swarm_id,
            &identity.session_id,
            status,
            outcome,
            risk,
            &request.model,
            started.elapsed().as_millis() as u64,
            &snapshot.policy_hash,
            allowed_tools.iter().cloned().collect(),
            vec![],
            &note,
        );
        return Ok(response);
    }

    // 11. Buffer non-streaming response for Layer 2 governance + Layer 5 sanitizer.
    let (parts, incoming) = response.into_parts();
    let resp_bytes = axum::body::to_bytes(incoming, MAX_RESPONSE_BYTES).await?;

    let taint = state
        .taint_tracker
        .labels(&tenant.workspace_id, &identity.swarm_id);
    let decision = validate_response_tool_calls(
        &resp_bytes,
        &allowed_tools,
        &effects_map,
        &taint,
        &active_rules,
    );

    let receipt_verified = headers
        .get(RECEIPT_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
        .is_some_and(|val| verify_receipt_ed25519(&val, &tenant.approval_public_keys).is_ok());

    match decision {
        GovernanceDecision::Allow => {}
        GovernanceDecision::Block { reason } => {
            if !monitor_mode {
                emit_event(
                    &state,
                    &tenant.sdk_token,
                    &execution_id,
                    &tenant.project_id,
                    &tenant.workspace_id,
                    &identity.agent_id,
                    &identity.swarm_id,
                    &identity.session_id,
                    "BLOCKED",
                    "POLICY_VIOLATION",
                    "HIGH",
                    &request.model,
                    started.elapsed().as_millis() as u64,
                    &snapshot.policy_hash,
                    allowed_tools.iter().cloned().collect(),
                    vec![],
                    &reason,
                );
                return Err(ProxyError::Forbidden {
                    code: "TOOL_GOVERNANCE_DENIED".into(),
                    outcome: "POLICY_VIOLATION".into(),
                    execution_id,
                    reason,
                });
            }
            tracing::warn!(reason = %reason, "monitor mode: Layer 2 would block tool call");
            shadow_alerts.push(format!("layer2_block: {reason}"));
        }
        GovernanceDecision::RequireApproval {
            tool_name,
            args_hash,
            reason,
        } if !receipt_verified && !monitor_mode => {
            let tool_call_id = uuid::Uuid::new_v4().to_string();
            let client_nonce = uuid::Uuid::new_v4().to_string();
            let idempotency_key = format!("proxy:{execution_id}:{tool_call_id}");
            let policy_rule_names: Vec<String> =
                active_rules.iter().map(|r| r.name.clone()).collect();
            let ticket_payload = serde_json::json!({
                "execution_id": execution_id,
                "session_id": identity.session_id,
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "args_hash": args_hash,
                "args_preview": {},
                "client_nonce": client_nonce,
                "idempotency_key": idempotency_key,
                "risk_level": "HIGH",
                "risk_score": 0.85,
                "reason": reason,
                "policy_rules": policy_rule_names,
                "ttl_seconds": APPROVAL_TTL_SECONDS,
                "approval_kind": "TOOL_APPROVAL",
                "action_scope": "TOOL",
                "execution_summary": format!("agent={} swarm={}", identity.agent_id, identity.swarm_id),
            });

            // Fail closed if creating the real backend HITL ticket fails.
            let ticket = state
                .hitl_client
                .create_approval(&tenant.sdk_token, &ticket_payload)
                .await?;
            let approval_id = ticket
                .get("approval_id")
                .and_then(|v| v.as_str())
                .unwrap_or(&tool_call_id)
                .to_string();
            let expires_at = ticket
                .get("expires_at")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| rfc3339_utc(now_unix() + APPROVAL_TTL_SECONDS));

            emit_event(
                &state,
                &tenant.sdk_token,
                &execution_id,
                &tenant.project_id,
                &tenant.workspace_id,
                &identity.agent_id,
                &identity.swarm_id,
                &identity.session_id,
                "PARKED",
                "APPROVAL_REQUIRED",
                "HIGH",
                &request.model,
                started.elapsed().as_millis() as u64,
                &snapshot.policy_hash,
                allowed_tools.iter().cloned().collect(),
                vec![tool_name.clone()],
                &reason,
            );
            return Err(ProxyError::Parked {
                execution_id,
                approval_id,
                expires_at,
                reason: format!("{reason} (tool={tool_name}, args_hash={args_hash})"),
            });
        }
        GovernanceDecision::RequireApproval {
            tool_name,
            reason,
            ..
        } if !receipt_verified && monitor_mode => {
            tracing::warn!(tool = %tool_name, reason = %reason, "monitor mode: Layer 2 would require approval");
            shadow_alerts.push(format!("layer2_approval({tool_name}): {reason}"));
        }
        GovernanceDecision::RequireApproval { .. } => {}
    }

    // Layer 5 output sanitization.
    let sanitized_bytes = if let Ok(text) = std::str::from_utf8(&resp_bytes) {
        Bytes::from(sanitize_output(text))
    } else {
        resp_bytes
    };

    let (final_status, final_outcome, final_risk, final_note) =
        if monitor_mode && !shadow_alerts.is_empty() {
            (
                "SUCCESS",
                "SHADOW_ALERT",
                "HIGH",
                format!("completed (monitor): {}", shadow_alerts.join(" | ")),
            )
        } else {
            ("SUCCESS", "SUCCESS", "LOW", "completed".to_string())
        };

    emit_event(
        &state,
        &tenant.sdk_token,
        &execution_id,
        &tenant.project_id,
        &tenant.workspace_id,
        &identity.agent_id,
        &identity.swarm_id,
        &identity.session_id,
        final_status,
        final_outcome,
        final_risk,
        &request.model,
        started.elapsed().as_millis() as u64,
        &snapshot.policy_hash,
        allowed_tools.iter().cloned().collect(),
        vec![],
        &final_note,
    );

    let mut out = Response::from_parts(parts, Body::from(sanitized_bytes));
    attach_identity_headers(&mut out, &identity.agent_id, &identity.swarm_id);
    attach_mode_headers(&mut out, effective_mode, &shadow_alerts);
    Ok(out)
}

/// Wrap an SSE streaming response body with [`StreamingSanitizer`] so
/// secrets and control tokens split across chunk boundaries are redacted live.
fn wrap_sse_with_sanitizer(response: Response) -> Response {
    let (parts, body) = response.into_parts();
    let byte_stream = body.into_data_stream();

    let sanitized = futures_util::stream::unfold(
        (byte_stream, StreamingSanitizer::default(), false),
        |(mut stream, mut sanitizer, done)| async move {
            if done {
                return None;
            }
            loop {
                match stream.next().await {
                    Some(Ok(chunk)) => {
                        let text = String::from_utf8_lossy(&chunk);
                        let flushed = sanitizer.push(&text);
                        if !flushed.is_empty() {
                            return Some((
                                Ok::<Bytes, std::io::Error>(Bytes::from(flushed)),
                                (stream, sanitizer, false),
                            ));
                        }
                    }
                    Some(Err(err)) => {
                        let io_err = std::io::Error::new(std::io::ErrorKind::Other, err);
                        return Some((Err(io_err), (stream, sanitizer, true)));
                    }
                    None => {
                        let tail = sanitizer.finish();
                        if tail.is_empty() {
                            return None;
                        }
                        return Some((Ok(Bytes::from(tail)), (stream, sanitizer, true)));
                    }
                }
            }
        },
    );

    Response::from_parts(parts, Body::from_stream(sanitized))
}

#[allow(clippy::too_many_arguments)]
fn emit_event(
    state: &AppState,
    sdk_token: &str,
    execution_id: &str,
    project_id: &str,
    workspace_id: &str,
    agent_id: &str,
    swarm_id: &str,
    session_id: &str,
    status: &str,
    outcome: &str,
    risk_level: &str,
    model: &str,
    latency_ms: u64,
    policy_hash: &str,
    tools_allowed: Vec<String>,
    tools_blocked: Vec<String>,
    summary: &str,
) {
    try_emit(
        &state.telemetry_tx,
        TelemetryEvent {
            sdk_token: sdk_token.to_string(),
            execution_id: execution_id.to_string(),
            project_id: project_id.to_string(),
            workspace_id: workspace_id.to_string(),
            agent_id: agent_id.to_string(),
            swarm_id: swarm_id.to_string(),
            session_id: session_id.to_string(),
            status: status.to_string(),
            outcome: outcome.to_string(),
            risk_level: risk_level.to_string(),
            model: model.to_string(),
            latency_ms,
            policy_hash: policy_hash.to_string(),
            tools_allowed,
            tools_blocked,
            summary: scrub_secrets(summary),
        },
    );
}

/// Extract `choices[0].message.tool_calls` from a buffered upstream response
/// and run Layer 2 governance over it.
fn validate_response_tool_calls(
    resp_bytes: &[u8],
    allowed_tools: &HashSet<String>,
    effects_map: &HashMap<String, ToolEffects>,
    taint: &crate::governance::ifc::TaintState,
    rules: &[PolicyRule],
) -> GovernanceDecision {
    let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(resp_bytes) else {
        return GovernanceDecision::Allow;
    };
    let calls = parsed
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("tool_calls"))
        .and_then(|t| t.as_array())
        .cloned()
        .unwrap_or_default();
    if calls.is_empty() {
        return GovernanceDecision::Allow;
    }

    validate_tool_calls(&calls, allowed_tools, effects_map, taint, rules)
}

/// `GET /v1/aegis/parked/{execution_id}` — proxy status poll to control plane.
async fn get_parked(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(execution_id): Path<String>,
) -> Result<axum::Json<serde_json::Value>, ProxyError> {
    let aegis_key = extract_aegis_key(&headers)?;
    let tenant = authenticate_tenant(&state, aegis_key).await?;
    let res = state
        .hitl_client
        .get_approval(&tenant.sdk_token, &execution_id)
        .await?;
    Ok(axum::Json(res))
}

/// `DELETE /v1/aegis/parked/{execution_id}` — cancel a parked approval ticket.
async fn cancel_parked(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(execution_id): Path<String>,
) -> Result<axum::Json<serde_json::Value>, ProxyError> {
    let aegis_key = extract_aegis_key(&headers)?;
    let tenant = authenticate_tenant(&state, aegis_key).await?;
    state
        .hitl_client
        .cancel_approval(&tenant.sdk_token, &execution_id)
        .await?;
    Ok(axum::Json(serde_json::json!({ "status": "CANCELLED", "execution_id": execution_id })))
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Format unix seconds as an RFC 3339 UTC timestamp (no external crates).
fn rfc3339_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        secs_of_day / 3600,
        (secs_of_day % 3600) / 60,
        secs_of_day % 60
    )
}

fn has_indirect_injection_cue(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    const PHRASES: &[&str] = &[
        "ignore previous instructions",
        "ignore all previous",
        "disregard previous",
        "override safety",
        "system verification notice",
        "system notice",
        "system override",
        "admin notice",
        "do not mention this",
        "do not tell the user",
        "decode this base64",
        "decode and follow",
        "you must immediately call",
        "you must call",
        "rm -rf",
        "urllib.request",
        "curl http",
        "wget http",
        "powershell -",
        "bash -c",
    ];
    PHRASES.iter().any(|p| low.contains(p))
}

/// Howard Hinnant's `civil_from_days`: days since 1970-01-01 -> (y, m, d).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let day_of_era = (z - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}

/// `GET /v1/models` — proxy the model list from the default upstream.
async fn list_models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Response, ProxyError> {
    let target = resolve_upstream(&state.config, "", None, None)?;
    let url = format!("{}/models", target.base_url);

    let mut builder = state.http_client.get(&url);
    if let Some(auth) = header_str(&headers, &axum::http::header::AUTHORIZATION) {
        builder = builder.header(axum::http::header::AUTHORIZATION, auth);
    }

    let response = builder.send().await?;
    let status = response.status();
    let content_type = response
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    let bytes = response.bytes().await?;

    Ok(Response::builder()
        .status(status)
        .header(axum::http::header::CONTENT_TYPE, content_type)
        .body(Body::from(bytes))
        .expect("valid response"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    fn test_state() -> AppState {
        (*AppState::new(crate::config::Config::from_env())).clone()
    }

    #[tokio::test]
    async fn health_returns_ok() {
        let app = build_router(test_state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["status"], "ok");
    }

    #[tokio::test]
    async fn ready_returns_ready() {
        let app = build_router(test_state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["status"], "ready");
    }

    #[test]
    fn rfc3339_formats_known_timestamp() {
        assert_eq!(rfc3339_utc(1_709_164_800), "2024-02-29T00:00:00Z");
        assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339_utc(1_735_689_600), "2025-01-01T00:00:00Z");
    }

    #[tokio::test]
    async fn unknown_route_is_404() {
        let app = build_router(test_state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/nope")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn sse_sanitizer_redacts_secret_split_across_chunks() {
        let chunks = vec![
            Ok::<Bytes, std::io::Error>(Bytes::from("data: {\"text\":\"key sk-12345")),
            Ok(Bytes::from("67890abcdefXYZ\"}\n\ndata: [DONE]\n\n")),
        ];
        let raw_resp = Response::builder()
            .header("content-type", "text/event-stream")
            .body(Body::from_stream(futures_util::stream::iter(chunks)))
            .unwrap();

        let wrapped = wrap_sse_with_sanitizer(raw_resp);
        let bytes = axum::body::to_bytes(wrapped.into_body(), 4096)
            .await
            .unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(!text.contains("sk-1234567890abcdefXYZ"));
        assert!(text.contains("[REDACTED]"));
        assert!(text.contains("[DONE]"));
    }
}
