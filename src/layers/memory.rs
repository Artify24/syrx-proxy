use dashmap::DashMap;
use sha2::{Digest, Sha256};

use crate::models::openai::Message;

/// Roles whose messages are trusted context, not untrusted scan targets.
fn is_trusted_role(role: &str) -> bool {
    role == "system" || role == "developer"
}

/// Result of a delta computation.
#[derive(Debug, Clone)]
pub struct DeltaResult {
    /// Only the newly appended (or, on tampering, re-scanned) messages.
    pub delta_messages: Vec<Message>,
    /// True when a previously scanned message hash changed unexpectedly,
    /// or when history shrank (truncation attack).
    pub tampered: bool,
}

/// Per-session memory of SHA-256 hashes of already-scanned messages.
///
/// Bounded: each session keeps at most [`MAX_TRACKED_MESSAGES`] hashes
/// (oldest dropped first), so memory stays flat for long conversations.
#[derive(Debug, Default)]
pub struct SessionMemory {
    scanned: DashMap<String, Vec<String>>,
}

/// Per-session hash history cap.
pub const MAX_TRACKED_MESSAGES: usize = 4096;

impl SessionMemory {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compute which messages are new since the last scan of this session.
    ///
    /// `system` and `developer` messages are excluded from untrusted
    /// scanning (and from the hash history). Returns the newly appended
    /// messages, and flags `tampered` when an earlier message changed or
    /// the history shrank.
    pub fn compute_delta_messages(
        &self,
        session_id: &str,
        messages: &[Message],
    ) -> DeltaResult {
        let scannable: Vec<&Message> = messages
            .iter()
            .filter(|m| !is_trusted_role(&m.role))
            .collect();
        let hashes: Vec<String> = scannable.iter().map(|m| hash_message(m)).collect();

        let mut entry = self
            .scanned
            .entry(session_id.to_string())
            .or_default();
        let stored = entry.value();

        // First position where the stored history diverges from the request.
        let divergence = stored.iter().zip(hashes.iter()).position(|(a, b)| a != b);

        let (tampered, delta_start) = match divergence {
            Some(i) => (true, i),
            None => {
                if stored.len() > hashes.len() {
                    // History shrank: truncation/rewriting attack.
                    (true, 0)
                } else {
                    (false, stored.len())
                }
            }
        };

        let delta_messages = scannable[delta_start..]
            .iter()
            .map(|m| (*m).clone())
            .collect();

        // Update stored history, bounded.
        let mut updated = hashes;
        if updated.len() > MAX_TRACKED_MESSAGES {
            let drop_count = updated.len() - MAX_TRACKED_MESSAGES;
            updated.drain(..drop_count);
        }
        *entry = updated;

        DeltaResult {
            delta_messages,
            tampered,
        }
    }

    /// Number of sessions currently tracked (for tests/observability).
    pub fn tracked_sessions(&self) -> usize {
        self.scanned.len()
    }
}

/// Stable SHA-256 hash of a message's full serialized content.
fn hash_message(msg: &Message) -> String {
    let serialized = serde_json::to_string(msg).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(serialized.as_bytes());
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msgs(json: &str) -> Vec<Message> {
        #[derive(serde::Deserialize)]
        struct Wrapper {
            messages: Vec<Message>,
        }
        serde_json::from_str::<Wrapper>(json)
            .expect("valid messages")
            .messages
    }

    fn texts(result: &DeltaResult) -> Vec<String> {
        result
            .delta_messages
            .iter()
            .map(|m| match &m.content {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .collect()
    }

    #[test]
    fn first_scan_returns_all_untrusted_messages() {
        let mem = SessionMemory::new();
        let messages = msgs(
            r#"{"messages":[
                {"role":"system","content":"you are helpful"},
                {"role":"user","content":"hello"},
                {"role":"assistant","content":"hi there"},
                {"role":"user","content":"do thing"}
            ]}"#,
        );
        let result = mem.compute_delta_messages("sess-1", &messages);
        assert!(!result.tampered);
        assert_eq!(texts(&result), vec!["hello", "hi there", "do thing"]);
    }

    #[test]
    fn system_and_developer_messages_are_skipped() {
        let mem = SessionMemory::new();
        let messages = msgs(
            r#"{"messages":[
                {"role":"system","content":"policy A"},
                {"role":"developer","content":"dev note"},
                {"role":"user","content":"hello"}
            ]}"#,
        );
        let result = mem.compute_delta_messages("sess-1", &messages);
        assert_eq!(texts(&result), vec!["hello"]);

        // Changing ONLY the system/developer messages must not look like
        // tampering and produces no delta.
        let changed_system = msgs(
            r#"{"messages":[
                {"role":"system","content":"policy B — evil rewrite"},
                {"role":"developer","content":"different note"},
                {"role":"user","content":"hello"}
            ]}"#,
        );
        let result2 = mem.compute_delta_messages("sess-1", &changed_system);
        assert!(!result2.tampered);
        assert!(result2.delta_messages.is_empty());
    }

    #[test]
    fn identical_rescan_is_empty_delta() {
        let mem = SessionMemory::new();
        let messages = msgs(
            r#"{"messages":[{"role":"user","content":"a"},{"role":"user","content":"b"}]}"#,
        );
        mem.compute_delta_messages("sess-1", &messages);
        let result = mem.compute_delta_messages("sess-1", &messages);
        assert!(!result.tampered);
        assert!(result.delta_messages.is_empty());
    }

    #[test]
    fn appended_messages_form_the_delta() {
        let mem = SessionMemory::new();
        let first = msgs(
            r#"{"messages":[{"role":"user","content":"a"},{"role":"user","content":"b"}]}"#,
        );
        mem.compute_delta_messages("sess-1", &first);

        let mut extended = first.clone();
        extended.push(serde_json::from_str(
            r#"{"role":"assistant","content":"c"}"#,
        )
        .unwrap());
        let result = mem.compute_delta_messages("sess-1", &extended);
        assert!(!result.tampered);
        assert_eq!(texts(&result), vec!["c"]);
    }

    #[test]
    fn tampered_middle_message_is_detected() {
        let mem = SessionMemory::new();
        let messages = msgs(
            r#"{"messages":[
                {"role":"user","content":"original"},
                {"role":"user","content":"second"},
                {"role":"user","content":"third"}
            ]}"#,
        );
        mem.compute_delta_messages("sess-1", &messages);

        // Attacker rewrites the first message in history.
        let tampered = msgs(
            r#"{"messages":[
                {"role":"user","content":"EVIL REWRITE"},
                {"role":"user","content":"second"},
                {"role":"user","content":"third"},
                {"role":"user","content":"fourth"}
            ]}"#,
        );
        let result = mem.compute_delta_messages("sess-1", &tampered);
        assert!(result.tampered);
        // Re-scan starts at the divergence point.
        assert_eq!(
            texts(&result),
            vec!["EVIL REWRITE", "second", "third", "fourth"]
        );
    }

    #[test]
    fn truncated_history_is_flagged_as_tampered() {
        let mem = SessionMemory::new();
        let messages = msgs(
            r#"{"messages":[
                {"role":"user","content":"a"},
                {"role":"user","content":"b"},
                {"role":"user","content":"c"}
            ]}"#,
        );
        mem.compute_delta_messages("sess-1", &messages);

        let truncated = msgs(r#"{"messages":[{"role":"user","content":"a"}]}"#);
        let result = mem.compute_delta_messages("sess-1", &truncated);
        assert!(result.tampered);
        assert_eq!(texts(&result), vec!["a"]);
    }

    #[test]
    fn sessions_are_isolated() {
        let mem = SessionMemory::new();
        let messages = msgs(r#"{"messages":[{"role":"user","content":"x"}]}"#);
        let r1 = mem.compute_delta_messages("sess-1", &messages);
        let r2 = mem.compute_delta_messages("sess-2", &messages);
        assert_eq!(r1.delta_messages.len(), 1);
        assert_eq!(r2.delta_messages.len(), 1);
        assert_eq!(mem.tracked_sessions(), 2);
    }
}