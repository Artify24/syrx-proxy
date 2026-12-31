use std::net::IpAddr;
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, header};
use axum::response::Response;
use bytes::Bytes;
use futures_util::TryStreamExt;

use crate::error::ProxyError;
use crate::state::AppState;

/// Resolved destination for a proxied request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamTarget {
    pub name: String,
    pub base_url: String,
}

/// Consecutive 5xx failures before the circuit opens for an upstream.
const CIRCUIT_FAILURE_THRESHOLD: u32 = 5;

/// Retryable status codes, retried only before streaming starts.
const RETRYABLE_STATUSES: [u16; 4] = [429, 502, 503, 504];

/// Backoff schedule (milliseconds) between retries.
const RETRY_BACKOFF_MS: [u64; 2] = [100, 300];

/// Header names understood by the proxy.
pub const PROVIDER_HEADER: &str = "x-syrx-provider";
pub const LEGACY_PROVIDER_HEADER: &str = "x-aegis-provider";
pub const UPSTREAM_URL_HEADER: &str = "x-aegis-upstream-url";

/// Resolve the upstream target for a request.
///
/// Priority (highest first):
/// 1. `X-Aegis-Upstream-Url` (SSRF-validated: https only unless
///    `AEGIS_ALLOW_HTTP_UPSTREAM=true`; loopback/private/link-local/metadata
///    hosts are rejected).
/// 2. `X-Aegis-Provider` header.
/// 3. Model-name auto-detection.
/// 4. `config.default_upstream_url`.
pub fn resolve_upstream(
    config: &crate::config::Config,
    model: &str,
    provider_header: Option<&str>,
    upstream_url_header: Option<&str>,
) -> Result<UpstreamTarget, ProxyError> {
    // 1. Explicit upstream URL — highest priority, SSRF-validated.
    if let Some(raw) = upstream_url_header {
        let base_url = validate_upstream_url(raw)?;
        return Ok(UpstreamTarget {
            name: "custom".to_string(),
            base_url,
        });
    }

    // 2. Explicit provider header.
    if let Some(provider) = provider_header {
        let target = match provider.to_ascii_lowercase().as_str() {
            "openai" => ("openai", "https://api.openai.com/v1"),
            "groq" => ("groq", "https://api.groq.com/openai/v1"),
            "nvidia" => ("nvidia", "https://integrate.api.nvidia.com/v1"),
            "ollama" => ("ollama", "http://127.0.0.1:11434/v1"),
            "anthropic" => ("anthropic", "https://api.anthropic.com/v1"),
            _ => ("default", config.default_upstream_url.as_str()),
        };
        return Ok(UpstreamTarget {
            name: target.0.to_string(),
            base_url: target.1.to_string(),
        });
    }

    // 3. Model-name auto-detection.
    let lowered = model.to_lowercase();
    let (name, url) = if lowered.starts_with("gpt-")
        || lowered.starts_with("o1")
        || lowered.starts_with("o3")
        || lowered.starts_with("o4")
    {
        ("openai", "https://api.openai.com/v1")
    } else if lowered.starts_with("llama-")
        || lowered.contains("versatile")
        || lowered.starts_with("qwen/")
    {
        ("groq", "https://api.groq.com/openai/v1")
    } else if lowered.starts_with("meta/") || lowered.starts_with("nvidia/") {
        ("nvidia", "https://integrate.api.nvidia.com/v1")
    } else {
        ("default", config.default_upstream_url.as_str())
    };
    Ok(UpstreamTarget {
        name: name.to_string(),
        base_url: url.to_string(),
    })
}

/// Whether plain-HTTP upstreams are permitted via `AEGIS_ALLOW_HTTP_UPSTREAM`.
fn http_upstream_allowed() -> bool {
    matches!(
        std::env::var("AEGIS_ALLOW_HTTP_UPSTREAM").ok().as_deref(),
        Some("true") | Some("TRUE") | Some("1")
    )
}

/// Validate a user-supplied upstream URL against SSRF risks.
///
/// Accepts only well-formed absolute `https://` URLs (or `http://` when
/// `AEGIS_ALLOW_HTTP_UPSTREAM=true`), and rejects loopback, private,
/// link-local, and known cloud-metadata hosts.
fn validate_upstream_url(raw: &str) -> Result<String, ProxyError> {
    let parsed = url::Url::parse(raw).map_err(|_| invalid_upstream())?;

    match parsed.scheme() {
        "https" => {}
        "http" if http_upstream_allowed() => {}
        _ => return Err(invalid_upstream()),
    }

    let host = parsed.host_str().unwrap_or("");
    if is_disallowed_host(host) {
        return Err(invalid_upstream());
    }

    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

fn invalid_upstream() -> ProxyError {
    ProxyError::BadRequest("Invalid X-Aegis-Upstream-Url".to_string())
}

/// True for hosts that must never be reachable as an upstream (SSRF guard).
fn is_disallowed_host(host: &str) -> bool {
    let host = host.to_ascii_lowercase();

    // Bare-name blocks.
    if host == "localhost" || host == "metadata.google.internal" {
        return true;
    }

    // Numeric hosts: loopback / private / link-local coverage.
    // `url::Url::host_str` returns IPv6 hosts bracketed, e.g. "[::1]".
    let host_for_ip = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(&host);
    if let Ok(ip) = host_for_ip.parse::<IpAddr>() {
        return match ip {
            // 127.0.0.0/8, 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16,
            // 169.254.0.0/16 (private/link-local per std).
            IpAddr::V4(v4) => {
                v4.is_loopback() || v4.is_private() || v4.is_link_local() || v4.is_unspecified()
            }
            // ::1, unspecified, fe80::/10, fc00::/7 (unique-local).
            IpAddr::V6(v6) => {
                v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.is_unicast_link_local()
                    || (v6.segments()[0] & 0xfe00) == 0xfc00
            }
        };
    }

    // Explicit prefix blocks (also catches dotted-quad text variants).
    host.starts_with("127.")
        || host.starts_with("10.")
        || host.starts_with("192.168.")
        || host.starts_with("169.254.")
        || host.starts_with("metadata.")
        || host.ends_with(".internal")
        || host.ends_with(".localhost")
        || (host.starts_with("172.")
            && host
                .split('.')
                .nth(1)
                .and_then(|o| o.parse::<u8>().ok())
                .is_some_and(|o| (16..=31).contains(&o)))
}

/// Forward a chat-completions request to `target`.
///
/// - Forwards the caller's `Authorization` header (never logged).
/// - Retries up to 2 times on 429/502/503/504 with 100ms/300ms backoff,
///   only before any streaming has started (status-code phase).
/// - Streams the response body untouched when `is_stream` is set.
/// - Tracks consecutive 5xx failures per upstream in a circuit breaker that
///   opens after 5 failures and resets on success.
pub async fn forward_chat(
    state: &AppState,
    target: &UpstreamTarget,
    auth_header: Option<&str>,
    body_bytes: Bytes,
    is_stream: bool,
) -> Result<Response, ProxyError> {
    // Circuit breaker: refuse to hammer an upstream that keeps failing.
    let consecutive_failures = state
        .upstream_failures
        .get(&target.name)
        .map(|c| *c)
        .unwrap_or(0);
    if consecutive_failures >= CIRCUIT_FAILURE_THRESHOLD {
        return Err(ProxyError::ModelUnavailable(format!(
            "upstream '{}' is disabled after {} consecutive failures",
            target.name, consecutive_failures
        )));
    }

    let url = format!("{}/chat/completions", target.base_url);
    let mut attempt = 0usize;

    loop {
        // NOTE: the Authorization header is intentionally never logged.
        let mut builder = state
            .http_client
            .post(&url)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(auth) = auth_header {
            builder = builder.header(header::AUTHORIZATION, auth);
        }
        let response = builder.body(body_bytes.clone()).send().await?;
        let status = response.status();

        // Retry only while we have not started streaming, and only for
        // retryable statuses.
        if RETRYABLE_STATUSES.contains(&status.as_u16()) && attempt < RETRY_BACKOFF_MS.len() {
            let backoff = Duration::from_millis(RETRY_BACKOFF_MS[attempt]);
            attempt += 1;
            tracing::warn!(
                upstream = %target.name,
                status = %status.as_u16(),
                attempt,
                "retrying upstream request"
            );
            tokio::time::sleep(backoff).await;
            continue;
        }

        // Terminal response: update the circuit breaker.
        if status.is_server_error() {
            *state
                .upstream_failures
                .entry(target.name.clone())
                .or_insert(0) += 1;
        } else if status.is_success() {
            state.upstream_failures.remove(&target.name);
        }

        let content_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .cloned()
            .unwrap_or_else(|| {
                header::HeaderValue::from_static("application/json")
            });

        if is_stream {
            let stream = response
                .bytes_stream()
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e));
            return Ok(Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .header(header::CACHE_CONTROL, "no-cache")
                .header(header::CONNECTION, "keep-alive")
                .body(Body::from_stream(stream))
                .expect("valid streaming response"));
        }

        let bytes = response.bytes().await?;
        return Ok(Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, content_type)
            .body(Body::from(bytes))
            .expect("valid response"));
    }
}

/// Extract the first value of a header as a string slice.
pub fn header_str<'a>(
    headers: &'a HeaderMap,
    name: &axum::http::HeaderName,
) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn config() -> Config {
        Config::from_env()
    }

    fn resolve(model: &str) -> UpstreamTarget {
        resolve_upstream(&config(), model, None, None).unwrap()
    }

    // ---- resolve_upstream: provider header ----

    #[test]
    fn provider_header_maps_to_known_providers() {
        let cases = [
            ("openai", "https://api.openai.com/v1"),
            ("groq", "https://api.groq.com/openai/v1"),
            ("nvidia", "https://integrate.api.nvidia.com/v1"),
            ("ollama", "http://127.0.0.1:11434/v1"),
            ("anthropic", "https://api.anthropic.com/v1"),
        ];
        for (provider, url) in cases {
            let target =
                resolve_upstream(&config(), "whatever", Some(provider), None).unwrap();
            assert_eq!(target.name, provider);
            assert_eq!(target.base_url, url);
        }
    }

    #[test]
    fn provider_header_case_insensitive() {
        let target = resolve_upstream(&config(), "x", Some("GroQ"), None).unwrap();
        assert_eq!(target.base_url, "https://api.groq.com/openai/v1");
    }

    #[test]
    fn unknown_provider_header_falls_back_to_default() {
        let cfg = config();
        let target =
            resolve_upstream(&cfg, "gpt-4o", Some("totally-unknown"), None).unwrap();
        assert_eq!(target.base_url, cfg.default_upstream_url);
    }

    // ---- resolve_upstream: model auto-detection ----

    #[test]
    fn model_auto_detect_openai() {
        for model in ["gpt-4o", "GPT-4-TURBO", "o1-preview", "o3-mini", "o4-mini"] {
            assert_eq!(resolve(model).name, "openai", "model={model}");
        }
    }

    #[test]
    fn model_auto_detect_groq() {
        for model in ["llama-3.3-70b", "Llama-3-8B", "qwen/2.5-coder", "meta-llama/versatile-x"] {
            assert_eq!(resolve(model).name, "groq", "model={model}");
        }
    }

    #[test]
    fn model_auto_detect_nvidia() {
        for model in ["meta/llama-3.1-405b", "nvidia/llama-3.1-nemotron"] {
            assert_eq!(resolve(model).name, "nvidia", "model={model}");
        }
    }

    #[test]
    fn unknown_model_uses_default_upstream() {
        let cfg = config();
        let target = resolve("some-random-model");
        assert_eq!(target.name, "default");
        assert_eq!(target.base_url, cfg.default_upstream_url);
    }

    #[test]
    fn provider_header_wins_over_model_detection() {
        let target = resolve_upstream(&config(), "gpt-4o", Some("groq"), None).unwrap();
        assert_eq!(target.name, "groq");
    }

    // ---- resolve_upstream: explicit upstream URL header (SSRF guard) ----

    #[test]
    fn upstream_url_header_https_public_allowed() {
        let target = resolve_upstream(
            &config(),
            "gpt-4o",
            Some("openai"),
            Some("https://api.together.xyz/v1"),
        )
        .expect("https public upstream should be allowed");
        assert_eq!(target.base_url, "https://api.together.xyz/v1");
        assert_eq!(target.name, "custom");
    }

    #[test]
    fn upstream_url_header_trailing_slash_normalized() {
        let target = resolve_upstream(
            &config(),
            "x",
            None,
            Some("https://api.together.xyz/v1/"),
        )
        .unwrap();
        assert_eq!(target.base_url, "https://api.together.xyz/v1");
    }

    #[test]
    fn upstream_url_header_rejects_cloud_metadata() {
        // http:// form: rejected (metadata host, and http disallowed by default).
        let err = resolve_upstream(
            &config(),
            "x",
            None,
            Some("http://169.254.169.254/latest/meta-data"),
        )
        .unwrap_err();
        assert!(matches!(err, ProxyError::BadRequest(m) if m.contains("Invalid X-Aegis-Upstream-Url")));

        // https:// form: still rejected — the host itself is link-local.
        let err = resolve_upstream(
            &config(),
            "x",
            None,
            Some("https://169.254.169.254/latest/meta-data"),
        )
        .unwrap_err();
        assert!(matches!(err, ProxyError::BadRequest(_)));

        // GCP metadata hostname.
        let err = resolve_upstream(
            &config(),
            "x",
            None,
            Some("https://metadata.google.internal/computeMetadata/v1/"),
        )
        .unwrap_err();
        assert!(matches!(err, ProxyError::BadRequest(_)));
    }

    #[test]
    fn upstream_url_header_rejects_loopback_private_link_local() {
        let bad = [
            "https://localhost/v1",
            "https://127.0.0.1:8000/v1",
            "https://10.0.0.5/v1",
            "https://172.16.0.9/v1",
            "https://172.31.255.254/v1",
            "https://192.168.1.1/v1",
            "https://[::1]/v1",
            "https://169.254.10.20/v1",
        ];
        for raw in bad {
            let err = resolve_upstream(&config(), "x", None, Some(raw)).unwrap_err();
            assert!(
                matches!(err, ProxyError::BadRequest(_)),
                "expected BadRequest for {raw}"
            );
        }
    }

    #[test]
    fn upstream_url_header_rejects_http_by_default() {
        // Even a public host over plain http is rejected unless
        // AEGIS_ALLOW_HTTP_UPSTREAM is set (ollama-style local http is
        // deliberately unreachable through this header).
        let err = resolve_upstream(
            &config(),
            "x",
            None,
            Some("http://example.com/v1"),
        )
        .unwrap_err();
        assert!(matches!(err, ProxyError::BadRequest(_)));
    }

    #[test]
    fn upstream_url_header_rejects_garbage() {
        for raw in ["not a url", "ftp://example.com/v1", "", "://broken"] {
            assert!(
                resolve_upstream(&config(), "x", None, Some(raw)).is_err(),
                "expected rejection for {raw:?}"
            );
        }
    }

    #[test]
    fn upstream_url_header_wins_over_provider_header() {
        let target = resolve_upstream(
            &config(),
            "gpt-4o",
            Some("openai"),
            Some("https://api.mistral.ai/v1"),
        )
        .unwrap();
        assert_eq!(target.name, "custom");
        assert_eq!(target.base_url, "https://api.mistral.ai/v1");
    }

    // ---- circuit breaker bookkeeping (pure logic on the map) ----

    #[test]
    fn circuit_counter_opens_after_threshold_and_resets() {
        let map = dashmap::DashMap::<String, u32>::new();
        // Simulate 5 consecutive failures.
        for _ in 0..5 {
            *map.entry("groq".to_string()).or_insert(0) += 1;
        }
        assert_eq!(map.get("groq").map(|c| *c), Some(5));
        assert!(map.get("groq").map(|c| *c >= CIRCUIT_FAILURE_THRESHOLD).unwrap_or(false));
        // Success resets.
        map.remove("groq");
        assert!(map.get("groq").is_none());
    }
}