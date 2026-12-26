use std::sync::Arc;
use std::time::Duration;

use axum::http::{StatusCode, header};
use dashmap::DashMap;
use serde::Deserialize;

use crate::auth::TenantContext;
use crate::error::ProxyError;
use crate::policy::PolicyRule;
use crate::policy::PolicySnapshot;
use crate::state::AppState;

/// Shape of the `GET {backend_url}/api/sdk/bootstrap` response.
/// Supports both `policies` (current backend) and `rules` field names.
#[derive(Debug, Deserialize)]
struct BootstrapResponse {
    policy_hash: String,
    #[serde(default)]
    version: u64,
    #[serde(default)]
    rules: Vec<PolicyRule>,
    #[serde(default)]
    policies: Vec<PolicyRule>,
}

/// Fetch a fresh policy snapshot from the backend.
///
/// Sends `Authorization: Bearer <token>` and `If-None-Match: "{policy_hash}"`
/// when provided; a 304 response yields `Ok(None)` meaning the cached snapshot
/// is still current.
pub async fn fetch_snapshot(
    client: &reqwest::Client,
    backend_url: &str,
    bearer_token: Option<&str>,
    if_none_match: Option<&str>,
) -> Result<Option<PolicySnapshot>, ProxyError> {
    let url = format!("{backend_url}/api/sdk/bootstrap");
    let mut builder = client.get(&url);
    if let Some(token) = bearer_token.filter(|t| !t.trim().is_empty()) {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {}", token.trim()));
    }
    if let Some(etag) = if_none_match {
        builder = builder.header(header::IF_NONE_MATCH, etag);
    }

    let response = builder.send().await?;

    if response.status() == StatusCode::NOT_MODIFIED {
        return Ok(None);
    }
    if !response.status().is_success() {
        return Err(ProxyError::Internal(format!(
            "policy bootstrap returned {}",
            response.status()
        )));
    }

    let parsed: BootstrapResponse = response
        .json()
        .await
        .map_err(|e| ProxyError::Internal(format!("invalid bootstrap response: {e}")))?;

    let rules = if !parsed.policies.is_empty() {
        parsed.policies
    } else {
        parsed.rules
    };

    Ok(Some(PolicySnapshot {
        policy_hash: parsed.policy_hash,
        rules,
        version: parsed.version,
    }))
}

/// Extract an optional `[agent:<pattern>]` prefix from a rule's name or
/// description so per-agent rules work with zero backend/frontend changes.
fn extract_bracket_agent_pattern(rule: &PolicyRule) -> Option<&str> {
    for text in [rule.name.as_str(), rule.description.as_str()] {
        let trimmed = text.trim_start();
        if let Some(rest) = trimmed.strip_prefix("[agent:") {
            if let Some(end) = rest.find(']') {
                let pat = rest[..end].trim();
                if !pat.is_empty() {
                    return Some(pat);
                }
            }
        }
    }
    None
}

/// Return `true` when `rule` applies to `agent_id`.
///
/// Supports:
/// - `scope == "global"` with no `agent_id` or `[agent:...]` tag -> matches all agents
/// - Explicit `rule.agent_id` (exact match or trailing `*` prefix wildcard)
/// - Zero-change `[agent:<pattern>]` tag in rule `name`/`description`
pub fn rule_matches_agent(rule: &PolicyRule, agent_id: &str) -> bool {
    let explicit = rule
        .agent_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let pattern = explicit.or_else(|| extract_bracket_agent_pattern(rule));

    match pattern {
        None => true,
        Some(pat) => {
            if let Some(prefix) = pat.strip_suffix('*') {
                agent_id.starts_with(prefix)
            } else {
                agent_id == pat
            }
        }
    }
}

/// Return only the rules in `snapshot` that apply to `agent_id`.
pub fn rules_for_agent(snapshot: &PolicySnapshot, agent_id: &str) -> Vec<PolicyRule> {
    snapshot
        .rules
        .iter()
        .filter(|r| rule_matches_agent(r, agent_id))
        .cloned()
        .collect()
}

/// Atomically swap the snapshot for a project.
pub fn apply_snapshot(
    snapshots: &DashMap<String, Arc<PolicySnapshot>>,
    project_id: &str,
    snapshot: PolicySnapshot,
) {
    snapshots.insert(project_id.to_string(), Arc::new(snapshot));
}

/// Refresh policies for every tenant currently in the auth cache.
pub async fn refresh_active_tenants(state: &AppState) {
    let tenants: Vec<Arc<TenantContext>> =
        state.auth_cache.iter().map(|(_, ctx)| ctx).collect();

    for tenant in tenants {
        let current_hash = state
            .policy_snapshots
            .get(&tenant.project_id)
            .map(|s| s.policy_hash.clone())
            .unwrap_or_else(|| tenant.policy_hash.clone());
        let etag = format!("\"{current_hash}\"");
        let bearer = if !tenant.sdk_token.trim().is_empty() {
            Some(tenant.sdk_token.as_str())
        } else if !tenant.api_key.trim().is_empty() {
            Some(tenant.api_key.as_str())
        } else {
            None
        };
        match fetch_snapshot(
            &state.http_client,
            &state.config.backend_url,
            bearer,
            Some(&etag),
        )
        .await
        {
            Ok(Some(snapshot)) => {
                if snapshot.policy_hash != current_hash {
                    tracing::info!(
                        project_id = %tenant.project_id,
                        old_hash = %current_hash,
                        new_hash = %snapshot.policy_hash,
                        "policy snapshot updated"
                    );
                    apply_snapshot(
                        &state.policy_snapshots,
                        &tenant.project_id,
                        snapshot,
                    );
                }
            }
            Ok(None) => {
                tracing::debug!(
                    project_id = %tenant.project_id,
                    "policy snapshot unchanged (304)"
                );
            }
            Err(err) => {
                tracing::warn!(
                    project_id = %tenant.project_id,
                    error = %err,
                    "policy refresh failed, keeping cached snapshot"
                );
            }
        }
    }
}

/// Spawn the background polling task. Runs forever, refreshing policies for
/// active cached tenants every `config.policy_poll_seconds`.
pub fn spawn_policy_poller(state: Arc<AppState>) {
    tokio::spawn(async move {
        let period = Duration::from_secs(state.config.policy_poll_seconds.max(1));
        let mut ticker = tokio::time::interval(period);
        // The first tick completes immediately; refresh right away, then
        // on every subsequent interval.
        loop {
            ticker.tick().await;
            refresh_active_tenants(&state).await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_snapshot_replaces_atomically() {
        let snapshots: DashMap<String, Arc<PolicySnapshot>> = DashMap::new();
        apply_snapshot(
            &snapshots,
            "proj-1",
            PolicySnapshot {
                policy_hash: "h1".into(),
                rules: vec![],
                version: 1,
            },
        );
        assert_eq!(snapshots.get("proj-1").unwrap().version, 1);

        apply_snapshot(
            &snapshots,
            "proj-1",
            PolicySnapshot {
                policy_hash: "h2".into(),
                rules: vec![PolicyRule {
                    id: "r1".into(),
                    name: "block-pii".into(),
                    scope: "prompt".into(),
                    description: String::new(),
                    agent_id: None,
                }],
                version: 2,
            },
        );
        let current = snapshots.get("proj-1").unwrap().clone();
        assert_eq!(current.policy_hash, "h2");
        assert_eq!(current.version, 2);
        assert_eq!(current.rules.len(), 1);
    }

    #[test]
    fn policy_rule_serializes_with_defaults() {
        let rule: PolicyRule = serde_json::from_str(
            r#"{"id":"r1","name":"n","scope":"s"}"#,
        )
        .unwrap();
        assert_eq!(rule.description, "");
        assert_eq!(rule.agent_id, None);
    }

    #[test]
    fn rules_for_agent_handles_global_exact_wildcard_and_prefix() {
        let snapshot = PolicySnapshot {
            policy_hash: "h".into(),
            version: 1,
            rules: vec![
                PolicyRule {
                    id: "g".into(),
                    name: "Global rule".into(),
                    scope: "global".into(),
                    description: String::new(),
                    agent_id: None,
                },
                PolicyRule {
                    id: "e".into(),
                    name: "Exact rule".into(),
                    scope: "agent".into(),
                    description: String::new(),
                    agent_id: Some("billing-bot".into()),
                },
                PolicyRule {
                    id: "w".into(),
                    name: "Wildcard rule".into(),
                    scope: "agent".into(),
                    description: String::new(),
                    agent_id: Some("finance-*".into()),
                },
                PolicyRule {
                    id: "b".into(),
                    name: "[agent:hr-bot] No salary leaks".into(),
                    scope: "global".into(),
                    description: String::new(),
                    agent_id: None,
                },
            ],
        };

        let billing: Vec<_> = rules_for_agent(&snapshot, "billing-bot")
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(billing, vec!["g", "e"]);

        let finance: Vec<_> = rules_for_agent(&snapshot, "finance-refund")
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(finance, vec!["g", "w"]);

        let hr: Vec<_> = rules_for_agent(&snapshot, "hr-bot")
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(hr, vec!["g", "b"]);
    }
}