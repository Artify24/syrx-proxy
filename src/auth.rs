use std::collections::HashMap;
use std::sync::Arc;

use axum::http::HeaderMap;
use sha2::{Digest, Sha256};

use crate::error::ProxyError;
use crate::models::openai::{ChatRequest, message_text};
use crate::policy::PolicyRule;
use crate::state::AppState;

/// Header carrying the tenant API key. Never logged, never used as a cache
/// key directly (only its SHA-256 hash is).
pub const SYRX_KEY_HEADER: &str = "x-syrx-key";
pub const AEGIS_KEY_HEADER: &str = "x-aegis-key";
pub const SESSION_HEADER: &str = "x-aegis-session-id";
pub const SWARM_HEADER: &str = "x-aegis-swarm-id";
pub const AGENT_HEADER: &str = "x-aegis-agent-id";

/// Authenticated tenant, cached after the first successful backend check.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct TenantContext {
    pub project_id: String,
    pub workspace_id: String,
    pub api_key: String,
    pub sdk_token: String,
    pub policies: Vec<PolicyRule>,
    pub approval_public_keys: HashMap<String, String>,
    pub policy_hash: String,
    pub security_override_enabled: bool,
}

/// Resolved agent identity for a single request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentIdentity {
    pub agent_id: String,
    pub swarm_id: String,
    pub session_id: String,
    pub is_auto_fingerprinted: bool,
}

/// First-seen agent metadata emitted to telemetry for dashboard discovery.
#[derive(Clone, Debug, serde::Serialize)]
pub struct DiscoveredAgent {
    pub agent_id: String,
    pub project_id: String,
    pub workspace_id: String,
    pub inferred_label: String,
    pub tool_names: Vec<String>,
    pub is_auto_fingerprinted: bool,
}

/// Infer a human-readable agent label from its system prompt and tool names.
pub fn infer_agent_label(system_prompt: &str, tool_names: &[String]) -> String {
    let combined = format!("{} {}", system_prompt, tool_names.join(" ")).to_lowercase();
    let has = |terms: &[&str]| terms.iter().any(|t| combined.contains(t));

    if has(&["finance", "invoice", "refund", "payment", "wire", "billing"]) {
        "Finance Agent".to_string()
    } else if has(&["patient", "medical", "diagnosis", "clinic", "hospital", "ehr"]) {
        "Healthcare Agent".to_string()
    } else if has(&["sql", "database", "deploy", "server", "k8s", "docker", "github", "shell"]) {
        "DevOps Agent".to_string()
    } else if has(&["email", "ticket", "support", "customer", "crm"]) {
        "Support Agent".to_string()
    } else if has(&["search", "browse", "research", "scrape", "fetch"]) {
        "Research Agent".to_string()
    } else if has(&["orchestrator", "delegate", "route", "planner", "coordinator"]) {
        "Orchestrator Agent".to_string()
    } else {
        "General Agent".to_string()
    }
}

/// Extract sorted tool names from an OpenAI chat request.
pub fn extract_tool_names(req: &ChatRequest) -> Vec<String> {
    let mut names: Vec<String> = req
        .tools
        .iter()
        .flatten()
        .filter_map(|tool| {
            tool.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .or_else(|| tool.get("name").and_then(|n| n.as_str()))
        })
        .map(str::to_string)
        .collect();
    names.sort();
    names
}

/// Extract the first system/developer prompt text from a request.
pub fn extract_system_prompt(req: &ChatRequest) -> String {
    req.messages
        .iter()
        .find(|m| m.role == "system" || m.role == "developer")
        .map(message_text)
        .unwrap_or_default()
}

/// Shape of the `POST {backend_url}/api/sdk/auth` response.
#[derive(Debug, serde::Deserialize)]
struct AuthResponse {
    project_id: String,
    #[serde(default)]
    workspace_id: Option<String>,
    #[serde(default)]
    sdk_token: Option<String>,
    #[serde(default)]
    policies: Vec<PolicyRule>,
    #[serde(default)]
    approval_public_keys: HashMap<String, String>,
    #[serde(default)]
    policy_hash: String,
    #[serde(default)]
    security_override_enabled: bool,
}

/// SHA-256 hex digest of the input.
pub fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

/// Extract the `X-Aegis-Key` header value, or fail with 401.
pub fn extract_aegis_key(headers: &HeaderMap) -> Result<&str, ProxyError> {
    headers
        .get(SYRX_KEY_HEADER)
        .or_else(|| headers.get(AEGIS_KEY_HEADER))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ProxyError::Unauthorized("missing X-Syrx-Key header".to_string())
        })
}

/// Authenticate an API key against the backend, with an in-memory cache
/// keyed by the SHA-256 of the key (the raw key is never a cache key).
///
/// The cache TTL comes from `config.auth_cache_ttl_seconds`.
pub async fn authenticate_tenant(
    state: &AppState,
    aegis_key: &str,
) -> Result<Arc<TenantContext>, ProxyError> {
    let key_hash = sha256_hex(aegis_key);

    if let Some(cached) = state.auth_cache.get(&key_hash).await {
        return Ok(cached);
    }

    // NOTE: the bearer token is intentionally never logged.
    let url = format!("{}/api/sdk/auth", state.config.backend_url);
    let response = state
        .http_client
        .post(&url)
        .header(
            axum::http::header::AUTHORIZATION,
            format!("Bearer {aegis_key}"),
        )
        .send()
        .await?;

    match response.status() {
        status if status == axum::http::StatusCode::UNAUTHORIZED
            || status == axum::http::StatusCode::FORBIDDEN => {
            return Err(ProxyError::Unauthorized(
                "invalid or revoked API key".to_string(),
            ));
        }
        status if !status.is_success() => {
            return Err(ProxyError::Internal(format!(
                "auth backend returned {status}"
            )));
        }
        _ => {}
    }

    let auth: AuthResponse = response
        .json()
        .await
        .map_err(|e| ProxyError::Internal(format!("invalid auth response: {e}")))?;

    let context = Arc::new(TenantContext {
        project_id: auth.project_id,
        workspace_id: auth.workspace_id.unwrap_or_default(),
        api_key: aegis_key.to_string(),
        sdk_token: auth.sdk_token.unwrap_or_default(),
        policies: auth.policies,
        approval_public_keys: auth.approval_public_keys,
        policy_hash: auth.policy_hash,
        security_override_enabled: auth.security_override_enabled,
    });

    state
        .auth_cache
        .insert(key_hash, context.clone())
        .await;

    Ok(context)
}

/// Resolve the agent identity for a request.
///
/// - `session_id`: `X-Aegis-Session-Id` header, else a fresh UUID v4.
/// - `swarm_id`: `X-Aegis-Swarm-Id` header, else the session id.
/// - `agent_id`: `X-Aegis-Agent-Id` header, else `req.user`, else an
///   auto-fingerprint derived from project id + system prompt + sorted tool
///   names (`auto_{sha256[..16]}`).
pub fn resolve_agent_identity(
    headers: &HeaderMap,
    project_id: &str,
    req: &ChatRequest,
) -> AgentIdentity {
    let header_value = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };

    let session_id =
        header_value(SESSION_HEADER).unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    let swarm_id = header_value(SWARM_HEADER).unwrap_or_else(|| session_id.clone());

    let (agent_id, is_auto_fingerprinted) =
        if let Some(agent) = header_value(AGENT_HEADER) {
            (agent, false)
        } else if let Some(user) = req
            .user
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            (user.to_string(), false)
        } else {
            let system_prompt = req
                .messages
                .iter()
                .find(|m| m.role == "system")
                .map(message_text)
                .unwrap_or_default();
            let mut tool_names: Vec<String> = req
                .tools
                .iter()
                .flatten()
                .filter_map(|tool| {
                    tool.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        .or_else(|| tool.get("name").and_then(|n| n.as_str()))
                })
                .map(str::to_string)
                .collect();
            tool_names.sort();
            let fingerprint_input = format!(
                "{project_id}|{system_prompt}|{}",
                tool_names.join(",")
            );
            (
                format!("auto_{}", &sha256_hex(&fingerprint_input)[..16]),
                true,
            )
        };

    AgentIdentity {
        agent_id,
        swarm_id,
        session_id,
        is_auto_fingerprinted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{HeaderValue, header};

    fn headers_with(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(
                header::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        map
    }

    fn request(json: &str) -> ChatRequest {
        serde_json::from_str(json).expect("valid ChatRequest")
    }

    const MINIMAL: &str =
        r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#;

    #[test]
    fn explicit_agent_header_wins() {
        let req = request(
            r#"{"model":"gpt-4o","user":"someone","messages":[{"role":"user","content":"hi"}]}"#,
        );
        let headers = headers_with(&[
            ("x-aegis-agent-id", "agent-explicit-1"),
            ("x-aegis-session-id", "sess-1"),
            ("x-aegis-swarm-id", "swarm-1"),
        ]);
        let identity = resolve_agent_identity(&headers, "proj-1", &req);
        assert_eq!(identity.agent_id, "agent-explicit-1");
        assert_eq!(identity.session_id, "sess-1");
        assert_eq!(identity.swarm_id, "swarm-1");
        assert!(!identity.is_auto_fingerprinted);
    }

    #[test]
    fn req_user_used_when_no_agent_header() {
        let req = request(
            r#"{"model":"gpt-4o","user":"user-42","messages":[{"role":"user","content":"hi"}]}"#,
        );
        let identity = resolve_agent_identity(&HeaderMap::new(), "proj-1", &req);
        assert_eq!(identity.agent_id, "user-42");
        assert!(!identity.is_auto_fingerprinted);
        // Session defaults to a UUID v4; swarm falls back to session.
        assert_eq!(identity.session_id.len(), 36);
        assert_eq!(identity.swarm_id, identity.session_id);
        uuid::Uuid::parse_str(&identity.session_id).expect("valid uuid v4");
    }

    #[test]
    fn auto_fingerprint_is_deterministic_and_prefixed() {
        let req = request(
            r#"{
                "model":"gpt-4o",
                "messages":[{"role":"system","content":"be helpful"},{"role":"user","content":"hi"}],
                "tools":[{"type":"function","function":{"name":"zebra_tool"}},
                        {"type":"function","function":{"name":"alpha_tool"}}]
            }"#,
        );
        let headers = HeaderMap::new();
        let a = resolve_agent_identity(&headers, "proj-9", &req);
        let b = resolve_agent_identity(&headers, "proj-9", &req);
        assert!(a.is_auto_fingerprinted);
        assert_eq!(a.agent_id, b.agent_id, "fingerprint must be stable");
        assert!(a.agent_id.starts_with("auto_"));
        let hash = &a.agent_id["auto_".len()..];
        assert_eq!(hash.len(), 16);
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));

        // Reference computation over the same input.
        let expected_input = "proj-9|be helpful|alpha_tool,zebra_tool";
        assert_eq!(hash, &sha256_hex(expected_input)[..16]);
    }

    #[test]
    fn auto_fingerprint_changes_with_project_or_prompt() {
        let req_a = request(MINIMAL);
        let req_b = request(
            r#"{"model":"gpt-4o","messages":[{"role":"system","content":"different"},{"role":"user","content":"hi"}]}"#,
        );
        let headers = HeaderMap::new();
        let a = resolve_agent_identity(&headers, "proj-1", &req_a);
        let b = resolve_agent_identity(&headers, "proj-2", &req_a);
        let c = resolve_agent_identity(&headers, "proj-1", &req_b);
        assert_ne!(a.agent_id, b.agent_id);
        assert_ne!(a.agent_id, c.agent_id);
    }

    #[test]
    fn empty_agent_header_falls_through_to_user() {
        let req = request(
            r#"{"model":"gpt-4o","user":"user-7","messages":[{"role":"user","content":"hi"}]}"#,
        );
        let headers = headers_with(&[("x-aegis-agent-id", "   ")]);
        let identity = resolve_agent_identity(&headers, "proj-1", &req);
        assert_eq!(identity.agent_id, "user-7");
        assert!(!identity.is_auto_fingerprinted);
    }

    #[test]
    fn sha256_hex_matches_known_vector() {
        // echo -n "abc" | sha256sum
        assert_eq!(
            sha256_hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn extract_aegis_key_requires_header() {
        assert!(extract_aegis_key(&HeaderMap::new()).is_err());
        let headers = headers_with(&[("x-aegis-key", "  ")])  ;
        assert!(extract_aegis_key(&headers).is_err());
        let headers = headers_with(&[("x-aegis-key", " key-abc ")]);
        assert_eq!(extract_aegis_key(&headers).unwrap(), "key-abc");
    }

    #[test]
    fn infer_agent_label_classifies_domains() {
        assert_eq!(
            infer_agent_label("You handle refunds", &["get_invoice".into()]),
            "Finance Agent"
        );
        assert_eq!(
            infer_agent_label("Clinical helper", &["read_patient".into()]),
            "Healthcare Agent"
        );
        assert_eq!(
            infer_agent_label("Deploy services", &["k8s_apply".into()]),
            "DevOps Agent"
        );
        assert_eq!(
            infer_agent_label("Route tasks to sub-agents", &[]),
            "Orchestrator Agent"
        );
        assert_eq!(infer_agent_label("Just chat", &[]), "General Agent");
    }
}