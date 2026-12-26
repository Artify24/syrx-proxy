use std::sync::Arc;
use std::time::Duration;

use dashmap::DashMap;
use moka::future::Cache;
use tokio::sync::Notify;

use crate::auth::sha256_hex;
use crate::error::ProxyError;
use crate::model_client::{KevScanMode, KevVerdict, ModelClient};

/// Security execution route chosen for a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum SecurityRoute {
    CacheHit,
    InstantBlock,
    Speculative,
    SyncGate,
}

/// Verdict cache + singleflight coalescing for concurrent swarm requests.
pub struct SecurityRouter {
    verdict_cache: Cache<String, KevVerdict>,
    inflight: DashMap<String, Arc<Notify>>,
}

impl Default for SecurityRouter {
    fn default() -> Self {
        Self::new(50_000, Duration::from_secs(300))
    }
}

impl SecurityRouter {
    pub fn new(max_capacity: u64, ttl: Duration) -> Self {
        Self {
            verdict_cache: Cache::builder()
                .max_capacity(max_capacity)
                .time_to_live(ttl)
                .build(),
            inflight: DashMap::new(),
        }
    }

    /// Compute the cache/singleflight key for `(policy_hash, normalized_delta)`.
    pub fn verdict_key(policy_hash: &str, text: &str) -> String {
        sha256_hex(&format!("{policy_hash}|{text}"))
    }

    /// Check cached verdict without invoking the model server.
    pub async fn get_cached(&self, key: &str) -> Option<KevVerdict> {
        self.verdict_cache.get(key).await
    }

    /// Choose the security execution route.
    pub fn select_route(
        &self,
        has_cache_hit: bool,
        has_untrusted_delta: bool,
        has_risky_tools: bool,
    ) -> SecurityRoute {
        if has_cache_hit {
            SecurityRoute::CacheHit
        } else if has_untrusted_delta || has_risky_tools {
            SecurityRoute::SyncGate
        } else {
            SecurityRoute::Speculative
        }
    }

    /// Evaluate `text` through Kev-0.8B in prompt mode (backward-compatible wrapper).
    pub async fn check_with_singleflight(
        &self,
        model_client: &ModelClient,
        policy_hash: &str,
        text: &str,
        monitor_mode: bool,
    ) -> Result<KevVerdict, ProxyError> {
        self.check_with_singleflight_with_mode(
            model_client,
            policy_hash,
            text,
            KevScanMode::Prompt,
            monitor_mode,
        )
        .await
    }

    /// Evaluate `text` through Kev-0.8B with explicit `KevScanMode`, verdict
    /// caching (keyed by mode), and singleflight coalescing so N identical
    /// concurrent swarm requests share 1 model call.
    pub async fn check_with_singleflight_with_mode(
        &self,
        model_client: &ModelClient,
        policy_hash: &str,
        text: &str,
        mode: KevScanMode,
        monitor_mode: bool,
    ) -> Result<KevVerdict, ProxyError> {
        let mode_tag = match mode {
            KevScanMode::Prompt => "prompt",
            KevScanMode::Output => "output",
        };
        let key = Self::verdict_key(policy_hash, &format!("{mode_tag}|{text}"));

        // Fast path: cache hit.
        if let Some(cached) = self.verdict_cache.get(&key).await {
            return Ok(cached);
        }

        // Singleflight: if another task is already evaluating this key, wait
        // for its notification and then read from cache.
        loop {
            if let Some(notify) = self.inflight.get(&key).map(|e| e.value().clone()) {
                let notified = notify.notified();
                notified.await;
                if let Some(cached) = self.verdict_cache.get(&key).await {
                    return Ok(cached);
                }
                // Leader failed without caching; loop to retry/lead.
                continue;
            }

            let notify = Arc::new(Notify::new());
            match self.inflight.entry(key.clone()) {
                dashmap::mapref::entry::Entry::Occupied(existing) => {
                    let existing_notify = existing.get().clone();
                    drop(existing);
                    existing_notify.notified().await;
                    if let Some(cached) = self.verdict_cache.get(&key).await {
                        return Ok(cached);
                    }
                    continue;
                }
                dashmap::mapref::entry::Entry::Vacant(slot) => {
                    slot.insert(notify.clone());
                }
            }

            // We are the leader: call Kev-0.8B, cache result, wake waiters.
            let result = model_client
                .score_sliding_window_with_mode(text, mode)
                .await;
            let final_result = match result {
                Ok(verdict) => {
                    self.verdict_cache.insert(key.clone(), verdict.clone()).await;
                    Ok(verdict)
                }
                Err(err) if monitor_mode => {
                    tracing::warn!(error = %err, "model server unavailable in monitor mode; allowing");
                    Ok(KevVerdict {
                        is_safe: true,
                        p_unsafe: 0.0,
                        reason: format!("monitor fallback: {err}"),
                    })
                }
                Err(err) => Err(err),
            };

            self.inflight.remove(&key);
            notify.notify_waiters();
            return final_result;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use axum::{Json, Router, routing::post};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn singleflight_coalesces_concurrent_requests() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = hits.clone();
        let app = Router::new().route(
            "/completion",
            post(move || {
                let c = hits_clone.clone();
                async move {
                    c.fetch_add(1, Ordering::Relaxed);
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    Json(serde_json::json!({
                        "content": "A",
                        "completion_probabilities": [{
                            "top_logprobs": [
                                {"token": "A", "logprob": -0.01},
                                {"token": "B", "logprob": -5.0}
                            ]
                        }]
                    }))
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _srv = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut cfg = Config::from_env();
        cfg.model_server_url = format!("http://{addr}");
        let model = ModelClient::from_config(reqwest::Client::new(), &cfg);
        let router = Arc::new(SecurityRouter::default());

        let mut handles = Vec::new();
        for _ in 0..10 {
            let r = router.clone();
            let m = model.clone();
            handles.push(tokio::spawn(async move {
                r.check_with_singleflight(&m, "pol-h1", "hello swarm", false)
                    .await
                    .unwrap()
            }));
        }

        for h in handles {
            let v = h.await.unwrap();
            assert!(v.is_safe);
        }

        assert_eq!(hits.load(Ordering::Relaxed), 1, "10 concurrent requests must coalesce to 1 call");
    }

    #[test]
    fn route_selection_matches_rules() {
        let router = SecurityRouter::default();
        assert_eq!(router.select_route(true, true, true), SecurityRoute::CacheHit);
        assert_eq!(router.select_route(false, true, false), SecurityRoute::SyncGate);
        assert_eq!(router.select_route(false, false, true), SecurityRoute::SyncGate);
        assert_eq!(router.select_route(false, false, false), SecurityRoute::Speculative);
    }
}
