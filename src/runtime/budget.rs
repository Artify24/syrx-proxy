use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dashmap::DashMap;

/// Lock-free runtime budget counters keyed by `(workspace_id, swarm_id, agent_id)`.
///
/// Tracks request count, token estimate, and per-minute tool-call velocity.
/// All counters are `AtomicU64` inside `DashMap` shards, so updates never
/// take a request-blocking lock beyond a shard grab.
#[derive(Debug, Default)]
pub struct RuntimeBudgets {
    requests: DashMap<String, AtomicU64>,
    token_estimates: DashMap<String, AtomicU64>,
    tool_velocity: DashMap<String, VelocityWindow>,
}

/// A tool-call counter reset every minute (wall-clock window).
#[derive(Debug)]
struct VelocityWindow {
    minute: AtomicU64,
    count: AtomicU64,
}

impl VelocityWindow {
    fn new() -> Self {
        Self {
            minute: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }
}

/// Composite counter key.
pub fn budget_key(workspace_id: &str, swarm_id: &str, agent_id: &str) -> String {
    format!("{workspace_id}|{swarm_id}|{agent_id}")
}

/// Current wall-clock minute since the unix epoch.
fn current_minute() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() / 60)
        .unwrap_or(0)
}

impl RuntimeBudgets {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one request; returns the new running total.
    pub fn record_request(&self, workspace_id: &str, swarm_id: &str, agent_id: &str) -> u64 {
        let entry = self
            .requests
            .entry(budget_key(workspace_id, swarm_id, agent_id))
            .or_insert_with(|| AtomicU64::new(0));
        entry.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Add an estimated token count; returns the new running total.
    pub fn record_tokens(
        &self,
        workspace_id: &str,
        swarm_id: &str,
        agent_id: &str,
        estimated: u64,
    ) -> u64 {
        let entry = self
            .token_estimates
            .entry(budget_key(workspace_id, swarm_id, agent_id))
            .or_insert_with(|| AtomicU64::new(0));
        entry.fetch_add(estimated, Ordering::Relaxed) + estimated
    }

    /// Record a tool call; returns the call count within the current minute.
    pub fn record_tool_call(&self, workspace_id: &str, swarm_id: &str, agent_id: &str) -> u64 {
        let entry = self
            .tool_velocity
            .entry(budget_key(workspace_id, swarm_id, agent_id))
            .or_insert_with(VelocityWindow::new);
        let minute = current_minute();
        if entry.minute.load(Ordering::Relaxed) != minute {
            // New minute window: reset the counter.
            entry.minute.store(minute, Ordering::Relaxed);
            entry.count.store(0, Ordering::Relaxed);
        }
        entry.count.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Record a tool call and check against an optional per-minute cap (0 = unlimited).
    pub fn record_and_check_tool_call(
        &self,
        workspace_id: &str,
        swarm_id: &str,
        agent_id: &str,
        max_per_minute: u64,
    ) -> Result<u64, String> {
        let count = self.record_tool_call(workspace_id, swarm_id, agent_id);
        if max_per_minute > 0 && count > max_per_minute {
            return Err(format!(
                "tool-call velocity limit exceeded ({count}/{max_per_minute} per minute)"
            ));
        }
        Ok(count)
    }

    /// Tool-call velocity for the current minute (0 outside the window).
    pub fn tool_call_velocity(&self, workspace_id: &str, swarm_id: &str, agent_id: &str) -> u64 {
        self.tool_velocity
            .get(&budget_key(workspace_id, swarm_id, agent_id))
            .map(|window| {
                if window.minute.load(Ordering::Relaxed) == current_minute() {
                    window.count.load(Ordering::Relaxed)
                } else {
                    0
                }
            })
            .unwrap_or(0)
    }

    /// Total requests recorded for the key.
    pub fn request_count(&self, workspace_id: &str, swarm_id: &str, agent_id: &str) -> u64 {
        self.requests
            .get(&budget_key(workspace_id, swarm_id, agent_id))
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(0)
    }

    /// Total estimated tokens recorded for the key.
    pub fn token_estimate(&self, workspace_id: &str, swarm_id: &str, agent_id: &str) -> u64 {
        self.token_estimates
            .get(&budget_key(workspace_id, swarm_id, agent_id))
            .map(|c| c.load(Ordering::Relaxed))
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_and_token_counters_accumulate() {
        let budgets = RuntimeBudgets::new();
        assert_eq!(budgets.record_request("ws", "sw", "ag"), 1);
        assert_eq!(budgets.record_request("ws", "sw", "ag"), 2);
        assert_eq!(budgets.record_request("ws", "sw", "ag"), 3);
        assert_eq!(budgets.request_count("ws", "sw", "ag"), 3);

        assert_eq!(budgets.record_tokens("ws", "sw", "ag", 120), 120);
        assert_eq!(budgets.record_tokens("ws", "sw", "ag", 80), 200);
        assert_eq!(budgets.token_estimate("ws", "sw", "ag"), 200);
    }

    #[test]
    fn counters_are_isolated_per_key() {
        let budgets = RuntimeBudgets::new();
        budgets.record_request("ws1", "sw1", "ag1");
        budgets.record_request("ws1", "sw1", "ag2");
        budgets.record_request("ws2", "sw1", "ag1");
        assert_eq!(budgets.request_count("ws1", "sw1", "ag1"), 1);
        assert_eq!(budgets.request_count("ws1", "sw1", "ag2"), 1);
        assert_eq!(budgets.request_count("ws2", "sw1", "ag1"), 1);
        assert_eq!(budgets.request_count("ws9", "sw9", "ag9"), 0);
    }

    #[test]
    fn tool_velocity_counts_within_minute() {
        let budgets = RuntimeBudgets::new();
        assert_eq!(budgets.record_tool_call("ws", "sw", "ag"), 1);
        assert_eq!(budgets.record_tool_call("ws", "sw", "ag"), 2);
        assert_eq!(budgets.record_tool_call("ws", "sw", "ag"), 3);
        assert_eq!(budgets.tool_call_velocity("ws", "sw", "ag"), 3);
        // Isolated per agent.
        assert_eq!(budgets.tool_call_velocity("ws", "sw", "other"), 0);
    }

    #[test]
    fn velocity_resets_when_minute_window_changes() {
        let budgets = RuntimeBudgets::new();
        budgets.record_tool_call("ws", "sw", "ag");
        budgets.record_tool_call("ws", "sw", "ag");

        // Simulate the stored window being from a previous minute.
        let key = budget_key("ws", "sw", "ag");
        budgets
            .tool_velocity
            .get_mut(&key)
            .unwrap()
            .minute
            .store(0, Ordering::Relaxed);

        // Outside the window, velocity reads as zero...
        assert_eq!(budgets.tool_call_velocity("ws", "sw", "ag"), 0);
        // ...and the next record resets the counter.
        assert_eq!(budgets.record_tool_call("ws", "sw", "ag"), 1);
        assert_eq!(budgets.tool_call_velocity("ws", "sw", "ag"), 1);
    }
}