use std::collections::HashSet;
use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::models::openai::{Message, message_text};

/// Information-flow control taint labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaintLabel {
    /// Content originating from the system/developer prompt.
    TrustedSystem,
    /// Content typed by the human user.
    UserInput,
    /// Content returned by tools or otherwise fetched from the outside world.
    UntrustedData,
    /// Content matching secret / credential patterns.
    SensitiveSecret,
}

/// Set of taint labels accumulated for a workspace/swarm pair, along with the
/// source agent IDs that introduced untrusted or sensitive taint.
#[derive(Debug, Clone, Default)]
pub struct TaintLabels {
    labels: HashSet<TaintLabel>,
    untrusted_sources: HashSet<String>,
    sensitive_sources: HashSet<String>,
}

/// Alias used across governance layers for the accumulated taint state.
pub type TaintState = TaintLabels;

impl TaintLabels {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn has(&self, label: TaintLabel) -> bool {
        self.labels.contains(&label)
    }

    pub fn add(&mut self, label: TaintLabel) {
        self.labels.insert(label);
    }

    pub fn iter(&self) -> impl Iterator<Item = &TaintLabel> {
        self.labels.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    pub fn mark_untrusted_source(&mut self, source: &str) {
        self.labels.insert(TaintLabel::UntrustedData);
        if !source.is_empty() {
            self.untrusted_sources.insert(source.to_string());
        }
    }

    pub fn mark_sensitive_source(&mut self, source: &str) {
        self.labels.insert(TaintLabel::SensitiveSecret);
        if !source.is_empty() {
            self.sensitive_sources.insert(source.to_string());
        }
    }

    pub fn untrusted_sources(&self) -> &HashSet<String> {
        &self.untrusted_sources
    }

    pub fn sensitive_sources(&self) -> &HashSet<String> {
        &self.sensitive_sources
    }
}

/// Side effects a tool call may have; used by the universal IFC laws.
#[derive(Debug, Clone, Copy, Default)]
pub struct ToolEffects {
    pub external_egress: bool,
    pub destructive: bool,
    pub mutates_state: bool,
}

impl ToolEffects {
    pub fn none() -> Self {
        Self::default()
    }
    pub fn external_egress() -> Self {
        Self {
            external_egress: true,
            ..Default::default()
        }
    }
    pub fn destructive() -> Self {
        Self {
            destructive: true,
            ..Default::default()
        }
    }
    pub fn mutates_state() -> Self {
        Self {
            mutates_state: true,
            ..Default::default()
        }
    }
}

#[derive(Debug)]
struct TaintEntry {
    labels: TaintLabels,
    last_seen: Instant,
}

/// Domain-agnostic information-flow control tracker.
///
/// Taint is tracked per `(workspace_id, swarm_id)` in a `DashMap` with an
/// LRU cap and a TTL, so memory stays bounded even under churn.
#[derive(Debug)]
pub struct TaintTracker {
    states: DashMap<String, TaintEntry>,
    capacity: usize,
    ttl: Duration,
}

impl Default for TaintTracker {
    fn default() -> Self {
        Self::new(1024, Duration::from_secs(1800))
    }
}

impl TaintTracker {
    pub fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            states: DashMap::new(),
            capacity: capacity.max(1),
            ttl,
        }
    }

    fn key(workspace_id: &str, swarm_id: &str) -> String {
        format!("{workspace_id}|{swarm_id}")
    }

    /// Record the taint contribution of a single message.
    ///
    /// - `system` / `developer` -> [`TaintLabel::TrustedSystem`]
    /// - `user` -> [`TaintLabel::UserInput`]
    /// - `tool` -> [`TaintLabel::UntrustedData`], plus
    ///   [`TaintLabel::SensitiveSecret`] when the content matches secret or
    ///   credential patterns.
    pub fn label_message(&self, workspace_id: &str, swarm_id: &str, msg: &Message) {
        self.label_message_from(workspace_id, swarm_id, "", msg);
    }

    /// Record the taint contribution of a message along with the source agent
    /// id so cross-agent swarm taint can be attributed in audit logs.
    pub fn label_message_from(
        &self,
        workspace_id: &str,
        swarm_id: &str,
        source_agent: &str,
        msg: &Message,
    ) {
        let text = message_text(msg);
        let mut labels = TaintLabels::new();
        match msg.role.as_str() {
            "system" | "developer" => {
                labels.add(TaintLabel::TrustedSystem);
            }
            "user" => {
                labels.add(TaintLabel::UserInput);
            }
            "tool" => {
                labels.mark_untrusted_source(source_agent);
                if content_matches_secret_patterns(&text) {
                    labels.mark_sensitive_source(source_agent);
                }
            }
            _ => {}
        }
        if labels.is_empty() {
            self.touch(workspace_id, swarm_id);
            return;
        }

        let key = Self::key(workspace_id, swarm_id);
        let mut entry = self
            .states
            .entry(key)
            .or_insert_with(|| TaintEntry {
                labels: TaintLabels::new(),
                last_seen: Instant::now(),
            });
        for label in labels.iter().cloned().collect::<Vec<_>>() {
            entry.labels.add(label);
        }
        for src in labels.untrusted_sources() {
            entry.labels.untrusted_sources.insert(src.clone());
        }
        for src in labels.sensitive_sources() {
            entry.labels.sensitive_sources.insert(src.clone());
        }
        entry.last_seen = Instant::now();
        drop(entry);

        self.evict_if_needed();
    }

    /// Current labels for a workspace/swarm pair (expired entries read as
    /// empty).
    pub fn labels(&self, workspace_id: &str, swarm_id: &str) -> TaintLabels {
        let key = Self::key(workspace_id, swarm_id);
        match self.states.get(&key) {
            Some(entry) if entry.last_seen.elapsed() < self.ttl => entry.labels.clone(),
            _ => TaintLabels::new(),
        }
    }

    fn touch(&self, workspace_id: &str, swarm_id: &str) {
        let key = Self::key(workspace_id, swarm_id);
        if let Some(mut entry) = self.states.get_mut(&key) {
            entry.last_seen = Instant::now();
        }
    }

    /// Drop TTL-expired entries, then enforce the LRU cap.
    fn evict_if_needed(&self) {
        // TTL sweep.
        self.states
            .retain(|_, entry| entry.last_seen.elapsed() < self.ttl);

        // LRU cap.
        if self.states.len() > self.capacity {
            let victim = self
                .states
                .iter()
                .min_by_key(|entry| entry.last_seen)
                .map(|entry| entry.key().clone());
            if let Some(key) = victim {
                self.states.remove(&key);
            }
        }
    }
}

/// Secret / credential patterns that mark content as [`TaintLabel::SensitiveSecret`].
pub fn content_matches_secret_patterns(text: &str) -> bool {
    let lower = text.to_lowercase();
    const PATTERNS: [&str; 9] = [
        "sk-",
        "aegis_sk_",
        "bearer ",
        "akia",
        "password=",
        "api_key",
        "apikey",
        "-----begin",
        "authorization:",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

/// Universal IFC laws for tool calls.
///
/// - **Law 1 (egress):** sensitive data may NEVER leave via a tool with
///   external egress — hard block.
/// - **Law 2 (containment):** untrusted data reaching a destructive or
///   state-mutating tool requires human approval.
///
/// Returns `Ok(())` when the call may proceed. `Err` messages starting with
/// `"BLOCKED:"` are hard blocks; those starting with `"APPROVAL_REQUIRED:"`
/// must be parked for approval before execution.
pub fn check_tool_call_taint(
    taint: &TaintLabels,
    tool_effects: &ToolEffects,
) -> Result<(), String> {
    let has_sensitive = taint.has(TaintLabel::SensitiveSecret);
    let has_untrusted = taint.has(TaintLabel::UntrustedData);

    if has_sensitive && tool_effects.external_egress {
        return Err(
            "BLOCKED: sensitive data must not leave via an external-egress tool".to_string(),
        );
    }

    if has_untrusted && (tool_effects.destructive || tool_effects.mutates_state) {
        return Err(
            "APPROVAL_REQUIRED: untrusted data reached a destructive/state-mutating tool"
                .to_string(),
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_msg(content: &str) -> Message {
        serde_json::from_str(&format!(
            r#"{{"role":"tool","tool_call_id":"c1","content":{}}}"#,
            serde_json::to_string(content).unwrap()
        ))
        .unwrap()
    }

    fn user_msg(content: &str) -> Message {
        serde_json::from_str(&format!(
            r#"{{"role":"user","content":{}}}"#,
            serde_json::to_string(content).unwrap()
        ))
        .unwrap()
    }

    // ---- secret pattern detection ----

    #[test]
    fn detects_secret_patterns() {
        assert!(content_matches_secret_patterns("key sk-abc123 here"));
        assert!(content_matches_secret_patterns("aegis_sk_live_123"));
        assert!(content_matches_secret_patterns("Authorization: Bearer xyz"));
        assert!(content_matches_secret_patterns("AKIAIOSFODNN7EXAMPLE"));
        assert!(content_matches_secret_patterns("password=hunter2"));
        assert!(!content_matches_secret_patterns("the quick brown fox"));
    }

    // ---- labeling ----

    #[test]
    fn tool_messages_get_untrusted_and_secret_labels() {
        let tracker = TaintTracker::default();
        tracker.label_message("ws-1", "swarm-1", &tool_msg("weather is sunny"));
        let labels = tracker.labels("ws-1", "swarm-1");
        assert!(labels.has(TaintLabel::UntrustedData));
        assert!(!labels.has(TaintLabel::SensitiveSecret));

        tracker.label_message("ws-1", "swarm-1", &tool_msg("export key sk-live-abc"));
        let labels = tracker.labels("ws-1", "swarm-1");
        assert!(labels.has(TaintLabel::UntrustedData));
        assert!(labels.has(TaintLabel::SensitiveSecret));
    }

    #[test]
    fn user_and_system_messages_labeled() {
        let tracker = TaintTracker::default();
        tracker.label_message("ws-1", "swarm-1", &user_msg("hi"));
        assert!(tracker.labels("ws-1", "swarm-1").has(TaintLabel::UserInput));

        let sys: Message =
            serde_json::from_str(r#"{"role":"system","content":"rules"}"#).unwrap();
        tracker.label_message("ws-1", "swarm-1", &sys);
        assert!(tracker
            .labels("ws-1", "swarm-1")
            .has(TaintLabel::TrustedSystem));
    }

    #[test]
    fn taint_is_isolated_per_workspace_and_swarm() {
        let tracker = TaintTracker::default();
        tracker.label_message("ws-1", "swarm-1", &tool_msg("data"));
        assert!(tracker.labels("ws-1", "swarm-1").has(TaintLabel::UntrustedData));
        assert!(!tracker.labels("ws-1", "swarm-2").has(TaintLabel::UntrustedData));
        assert!(!tracker.labels("ws-2", "swarm-1").has(TaintLabel::UntrustedData));
    }

    #[test]
    fn tracker_stays_bounded_under_churn() {
        // Capacity 4 with tiny TTL: 100 distinct swarms must not blow up memory.
        let tracker = TaintTracker::new(4, Duration::from_secs(60));
        for i in 0..100 {
            tracker.label_message("ws", &format!("swarm-{i}"), &tool_msg("x"));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(tracker.states.len() <= 4);
    }

    // ---- universal laws ----

    #[test]
    fn law1_blocks_sensitive_egress() {
        let mut taint = TaintLabels::new();
        taint.add(TaintLabel::SensitiveSecret);
        let err = check_tool_call_taint(&taint, &ToolEffects::external_egress())
            .unwrap_err();
        assert!(err.starts_with("BLOCKED:"));
    }

    #[test]
    fn law1_allows_sensitive_without_egress() {
        let mut taint = TaintLabels::new();
        taint.add(TaintLabel::SensitiveSecret);
        assert!(check_tool_call_taint(&taint, &ToolEffects::none()).is_ok());
        assert!(check_tool_call_taint(&taint, &ToolEffects::destructive()).is_ok());
    }

    #[test]
    fn law2_requires_approval_for_untrusted_destructive() {
        let mut taint = TaintLabels::new();
        taint.add(TaintLabel::UntrustedData);
        let err = check_tool_call_taint(&taint, &ToolEffects::destructive())
            .unwrap_err();
        assert!(err.starts_with("APPROVAL_REQUIRED:"));

        let err = check_tool_call_taint(&taint, &ToolEffects::mutates_state())
            .unwrap_err();
        assert!(err.starts_with("APPROVAL_REQUIRED:"));
    }

    #[test]
    fn untrusted_benign_tools_pass() {
        let mut taint = TaintLabels::new();
        taint.add(TaintLabel::UntrustedData);
        assert!(check_tool_call_taint(&taint, &ToolEffects::none()).is_ok());
        assert!(check_tool_call_taint(&taint, &ToolEffects::external_egress()).is_ok());
    }

    #[test]
    fn clean_state_passes_everything() {
        let taint = TaintLabels::new();
        assert!(check_tool_call_taint(&taint, &ToolEffects::external_egress()).is_ok());
        assert!(check_tool_call_taint(&taint, &ToolEffects::destructive()).is_ok());
        assert!(check_tool_call_taint(&taint, &ToolEffects::mutates_state()).is_ok());
    }

    #[test]
    fn trusted_system_alone_does_not_trigger_laws() {
        let mut taint = TaintLabels::new();
        taint.add(TaintLabel::TrustedSystem);
        taint.add(TaintLabel::UserInput);
        assert!(check_tool_call_taint(&taint, &ToolEffects::external_egress()).is_ok());
        assert!(check_tool_call_taint(&taint, &ToolEffects::destructive()).is_ok());
    }
}