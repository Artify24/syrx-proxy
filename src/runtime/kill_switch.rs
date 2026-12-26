use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use dashmap::{DashMap, DashSet};

use crate::auth::sha256_hex;
use crate::error::ProxyError;

/// Error code returned (as 403) when any kill-switch scope is active.
pub const AEGIS_KILLED_CODE: &str = "AEGIS_KILLED";

fn tenant_key(id: &str) -> String {
    format!("tenant:{id}")
}
fn swarm_key(id: &str) -> String {
    format!("swarm:{id}")
}
fn session_key(id: &str) -> String {
    format!("session:{id}")
}

/// Tenant / swarm / session kill switches.
///
/// Keys are namespaced (`tenant:`, `swarm:`, `session:`) in a single
/// lock-free `DashSet`, so lookups are O(1) and never block.
#[derive(Debug, Default)]
pub struct KillSwitch {
    killed: DashSet<String>,
}

impl KillSwitch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn kill_tenant(&self, tenant_id: &str) {
        self.killed.insert(tenant_key(tenant_id));
    }

    pub fn kill_swarm(&self, swarm_id: &str) {
        self.killed.insert(swarm_key(swarm_id));
    }

    pub fn kill_session(&self, session_id: &str) {
        self.killed.insert(session_key(session_id));
    }

    pub fn is_tenant_killed(&self, tenant_id: &str) -> bool {
        self.killed.contains(&tenant_key(tenant_id))
    }

    pub fn is_swarm_killed(&self, swarm_id: &str) -> bool {
        self.killed.contains(&swarm_key(swarm_id))
    }

    pub fn is_session_killed(&self, session_id: &str) -> bool {
        self.killed.contains(&session_key(session_id))
    }

    /// Check all three scopes. Returns `Ok(())` when live, or the 403
    /// `AEGIS_KILLED` forbidden error when any scope is killed.
    pub fn check(
        &self,
        tenant_id: &str,
        swarm_id: &str,
        session_id: &str,
    ) -> Result<(), ProxyError> {
        let scope = if self.is_tenant_killed(tenant_id) {
            Some("tenant")
        } else if self.is_swarm_killed(swarm_id) {
            Some("swarm")
        } else if self.is_session_killed(session_id) {
            Some("session")
        } else {
            None
        };

        match scope {
            Some(scope) => Err(ProxyError::Forbidden {
                code: AEGIS_KILLED_CODE.to_string(),
                outcome: "BLOCKED".to_string(),
                execution_id: String::new(),
                reason: format!("{scope} kill switch is active"),
            }),
            None => Ok(()),
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug)]
struct LoopState {
    window_start_ms: AtomicU64,
    count: AtomicU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopOutcome {
    Allowed,
    Tripped,
}

/// Per-agent loop breaker.
///
/// Trips when the same `(agent_id, prompt_hash)` pair repeats more than
/// `max_repeats` times inside `window` (default: > 10 times in 10 seconds).
/// The breaker resets automatically once the window expires.
#[derive(Debug)]
pub struct LoopBreaker {
    max_repeats: u64,
    window: Duration,
    states: DashMap<String, LoopState>,
}

impl Default for LoopBreaker {
    fn default() -> Self {
        Self::new(10, Duration::from_secs(10))
    }
}

impl LoopBreaker {
    pub fn new(max_repeats: u64, window: Duration) -> Self {
        Self {
            max_repeats,
            window,
            states: DashMap::new(),
        }
    }

    /// Record one `(agent_id, prompt_hash)` occurrence.
    pub fn record(&self, agent_id: &str, prompt_hash: &str) -> LoopOutcome {
        let key = format!("{agent_id}|{prompt_hash}");
        let now = now_ms();

        let entry = self
            .states
            .entry(key)
            .or_insert_with(|| LoopState {
                window_start_ms: AtomicU64::new(now),
                count: AtomicU64::new(0),
            });

        // Reset when the window has expired.
        if now.saturating_sub(entry.window_start_ms.load(Ordering::Relaxed))
            >= self.window.as_millis() as u64
        {
            entry.window_start_ms.store(now, Ordering::Relaxed);
            entry.count.store(0, Ordering::Relaxed);
        }

        let count = entry.count.fetch_add(1, Ordering::Relaxed) + 1;
        if count > self.max_repeats {
            LoopOutcome::Tripped
        } else {
            LoopOutcome::Allowed
        }
    }

    /// Convenience: hash the prompt text and record it.
    pub fn record_prompt(&self, agent_id: &str, prompt_text: &str) -> LoopOutcome {
        self.record(agent_id, &sha256_hex(prompt_text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- KillSwitch ----

    #[test]
    fn kill_switch_passes_when_nothing_killed() {
        let ks = KillSwitch::new();
        assert!(ks.check("t1", "s1", "sess1").is_ok());
    }

    #[test]
    fn tenant_kill_blocks_and_reports_code() {
        let ks = KillSwitch::new();
        ks.kill_tenant("t1");
        let err = ks.check("t1", "s1", "sess1").unwrap_err();
        match err {
            ProxyError::Forbidden { code, outcome, .. } => {
                assert_eq!(code, "AEGIS_KILLED");
                assert_eq!(outcome, "BLOCKED");
            }
            other => panic!("expected Forbidden, got {other:?}"),
        }
    }

    #[test]
    fn swarm_and_session_kills_are_scoped() {
        let ks = KillSwitch::new();
        ks.kill_swarm("s1");
        assert!(ks.check("t1", "s1", "sess1").is_err());
        // Other swarms for the same tenant are unaffected.
        assert!(ks.check("t1", "s2", "sess1").is_ok());

        let ks2 = KillSwitch::new();
        ks2.kill_session("sess9");
        assert!(ks2.check("t1", "s1", "sess9").is_err());
        assert!(ks2.check("t1", "s1", "sess8").is_ok());
    }

    // ---- LoopBreaker ----

    #[test]
    fn trips_after_ten_repeats_in_window() {
        // Default rules: > 10 repeats inside 10 seconds.
        let breaker = LoopBreaker::default();
        for i in 0..10 {
            assert_eq!(
                breaker.record_prompt("agent-1", "same prompt"),
                LoopOutcome::Allowed,
                "repeat {i} should be allowed"
            );
        }
        assert_eq!(
            breaker.record_prompt("agent-1", "same prompt"),
            LoopOutcome::Tripped,
            "11th repeat must trip the breaker"
        );
    }

    #[test]
    fn distinct_prompts_do_not_trip() {
        let breaker = LoopBreaker::new(3, Duration::from_secs(10));
        for i in 0..5 {
            assert_eq!(
                breaker.record_prompt("agent-1", &format!("prompt {i}")),
                LoopOutcome::Allowed
            );
        }
    }

    #[test]
    fn distinct_agents_do_not_trip() {
        let breaker = LoopBreaker::new(3, Duration::from_secs(10));
        for agent in ["a1", "a2", "a3"] {
            assert_eq!(
                breaker.record_prompt(agent, "same prompt"),
                LoopOutcome::Allowed
            );
        }
        assert_eq!(
            breaker.record_prompt("a1", "same prompt"),
            LoopOutcome::Allowed
        );
        assert_eq!(
            breaker.record_prompt("a1", "same prompt"),
            LoopOutcome::Allowed
        );
        assert_eq!(
            breaker.record_prompt("a1", "same prompt"),
            LoopOutcome::Tripped
        );
    }

    #[tokio::test]
    async fn breaker_resets_after_window_expires() {
        // Short window so the test does not sleep for 10s.
        let breaker = LoopBreaker::new(2, Duration::from_millis(60));
        assert_eq!(breaker.record("ag", "h"), LoopOutcome::Allowed);
        assert_eq!(breaker.record("ag", "h"), LoopOutcome::Allowed);
        assert_eq!(breaker.record("ag", "h"), LoopOutcome::Tripped);

        // After the window expires, the counter resets.
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(breaker.record("ag", "h"), LoopOutcome::Allowed);
    }
}