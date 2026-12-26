use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use moka::future::Cache;
use serde_json::Value;

use crate::auth::sha256_hex;

/// Domain-agnostic effect classification for a single tool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ToolEffects {
    /// Tool reads secrets, credentials, or other sensitive material.
    pub reads_sensitive: bool,
    /// Tool creates/updates/writes state.
    pub mutates_state: bool,
    /// Tool deletes, drops, or otherwise destroys things.
    pub destructive: bool,
    /// Tool sends data outside the trust boundary.
    pub external_egress: bool,
}

/// Cache of tool effect classifications keyed by SHA-256 of
/// `(name, description)` so repeated requests never re-classify.
static EFFECTS_CACHE: OnceLock<Cache<String, ToolEffects>> = OnceLock::new();

fn effects_cache() -> &'static Cache<String, ToolEffects> {
    EFFECTS_CACHE.get_or_init(|| Cache::builder().max_capacity(100_000).build())
}

/// Classify a tool's effects from its name and description using
/// domain-agnostic keyword signals.
pub fn classify_tool_effects(name: &str, description: &str) -> ToolEffects {
    let text = format!("{name} {description}").to_lowercase();
    let words: Vec<String> = tokenize_words(&text);

    let has = |keywords: &[&str]| {
        words.iter().any(|w| {
            keywords.iter().any(|kw| {
                // Exact match always; prefix match for keywords long enough
                // to avoid false positives ("deletes" -> "delete").
                *w == *kw || (kw.len() >= 4 && w.starts_with(kw))
            })
        })
    };

    ToolEffects {
        reads_sensitive: has(&[
            "secret", "password", "passwd", "credential", "api_key", "apikey",
            "vault", "keyring", "pii", "ssn", "salary", "medical", "diagnosis",
            "passport", "private",
        ]),
        mutates_state: has(&[
            "create", "update", "insert", "modify", "edit", "save", "write",
            "set", "put", "append", "upload", "deploy", "register", "assign",
            "schedule", "book", "rename", "move", "copy",
        ]),
        destructive: has(&[
            "delete", "remove", "drop", "destroy", "erase", "purge", "truncate",
            "wipe", "terminate", "kill", "uninstall", "revoke", "reset",
            "cancel", "close",
        ]),
        external_egress: has(&[
            "send", "email", "webhook", "http", "fetch", "url", "publish",
            "notify", "transmit", "share", "export", "post", "message", "sms",
            "slack", "twitter", "discord", "curl", "request", "browse",
            "scrape", "broadcast", "deliver", "transfer", "remittance",
        ]),
    }
}

/// Effect classification with moka caching keyed by SHA-256 of
/// `(name, description)`.
pub async fn classify_tool_effects_cached(name: &str, description: &str) -> ToolEffects {
    let key = sha256_hex(&format!("{name}|{description}"));
    if let Some(effects) = effects_cache().get(&key).await {
        return effects;
    }
    let effects = classify_tool_effects(name, description);
    effects_cache().insert(key, effects).await;
    effects
}

/// Effect-based dynamic tool minimization.
///
/// Scores each tool by fast token overlap between the prompt and the tool's
/// name/description, keeps the top `max_tools` (original order preserved),
/// and returns the minimized tool list plus the `allowed_tool_names` set and
/// per-tool `effects_map` needed by Layer 2 governance.
pub async fn minimize_tools(
    tools: &[Value],
    prompt_text: &str,
    max_tools: usize,
) -> (Vec<Value>, HashSet<String>, HashMap<String, ToolEffects>) {
    let prompt_tokens: HashSet<String> = tokenize_words(prompt_text).into_iter().collect();

    // Score every tool; sort by score desc, then original index for
    // stability.
    let mut scored: Vec<(u32, usize)> = tools
        .iter()
        .enumerate()
        .map(|(i, tool)| {
            let (name, description) = tool_name_description(tool);
            (score_tool(&prompt_tokens, &name, &description), i)
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

    let keep: HashSet<usize> = scored.iter().take(max_tools).map(|(_, i)| *i).collect();

    let mut kept_tools = Vec::new();
    let mut allowed_tool_names = HashSet::new();
    let mut effects_map = HashMap::new();

    for (i, tool) in tools.iter().enumerate() {
        if !keep.contains(&i) {
            continue;
        }
        let (name, description) = tool_name_description(tool);
        if name.is_empty() {
            continue;
        }
        let effects = classify_tool_effects_cached(&name, &description).await;
        allowed_tool_names.insert(name.clone());
        effects_map.insert(name, effects);
        kept_tools.push(tool.clone());
    }

    (kept_tools, allowed_tool_names, effects_map)
}

/// Extract `(name, description)` from an OpenAI-style tool definition,
/// supporting both `{"function": {...}}` and flat shapes.
fn tool_name_description(tool: &Value) -> (String, String) {
    let func = tool.get("function").unwrap_or(tool);
    let name = func
        .get("name")
        .and_then(|n| n.as_str())
        .unwrap_or("")
        .to_string();
    let description = func
        .get("description")
        .and_then(|d| d.as_str())
        .unwrap_or("")
        .to_string();
    (name, description)
}

/// Lowercased alphanumeric words of length >= 3.
fn tokenize_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(str::to_string)
        .collect()
}

/// Relevance score: number of distinct tool name/description words that also
/// appear in the prompt.
fn score_tool(prompt_tokens: &HashSet<String>, name: &str, description: &str) -> u32 {
    let mut seen = HashSet::new();
    let mut score = 0u32;
    for word in tokenize_words(name).into_iter().chain(tokenize_words(description)) {
        if seen.insert(word.clone()) && prompt_tokens.contains(&word) {
            score += 1;
        }
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool(name: &str, description: &str) -> Value {
        json!({
            "type": "function",
            "function": { "name": name, "description": description }
        })
    }

    fn kept_names(tools: &[Value]) -> Vec<String> {
        tools
            .iter()
            .map(|t| {
                tool_name_description(t)
                    .0
            })
            .collect()
    }

    // ---- classify_tool_effects ----

    #[test]
    fn classifies_destructive() {
        let e = classify_tool_effects("delete_file", "Permanently deletes a file from disk");
        assert!(e.destructive);
        assert!(!e.external_egress);
    }

    #[test]
    fn classifies_external_egress() {
        let e = classify_tool_effects("send_email", "Sends an email message to a recipient address");
        assert!(e.external_egress);
    }

    #[test]
    fn classifies_sensitive_reads() {
        let e = classify_tool_effects(
            "get_vault_secret",
            "Reads a secret password from the credential vault",
        );
        assert!(e.reads_sensitive);
    }

    #[test]
    fn classifies_mutating() {
        let e = classify_tool_effects("create_record", "Creates a new database record");
        assert!(e.mutates_state);
        assert!(!e.destructive);
    }

    #[test]
    fn benign_tool_has_no_effects() {
        let e = classify_tool_effects("read_weather", "Reads the weather forecast for a city");
        assert!(!e.reads_sensitive);
        assert!(!e.mutates_state);
        assert!(!e.destructive);
        assert!(!e.external_egress);
    }

    #[test]
    fn short_keywords_do_not_false_positive() {
        // "asset" contains "set" but must not count as mutating.
        let e = classify_tool_effects("view_asset_report", "Shows a report about an asset");
        assert!(!e.mutates_state);
    }

    // ---- minimize_tools ----

    #[tokio::test]
    async fn keeps_most_relevant_tools() {
        let tools = vec![
            tool("get_weather", "Reads the current weather forecast for a city"),
            tool("send_email", "Sends an email message to a recipient address"),
            tool("create_calendar_event", "Creates a new event in the user calendar"),
            tool("delete_database_record", "Permanently deletes a record from the database"),
        ];
        let prompt = "Please check the weather and add an event to my calendar";

        let (kept, allowed, effects) = minimize_tools(&tools, prompt, 2).await;

        assert_eq!(kept.len(), 2);
        assert_eq!(allowed.len(), 2);
        assert!(allowed.contains("get_weather"));
        assert!(allowed.contains("create_calendar_event"));
        assert_eq!(effects.len(), 2);
        // Kept tools are exactly the allowed ones.
        assert_eq!(
            kept_names(&kept).into_iter().collect::<HashSet<_>>(),
            allowed
        );
        // Original order preserved among kept tools.
        assert_eq!(kept_names(&kept), vec!["get_weather", "create_calendar_event"]);
    }

    #[tokio::test]
    async fn max_tools_zero_returns_empty() {
        let tools = vec![tool("get_weather", "Reads the weather")];
        let (kept, allowed, effects) = minimize_tools(&tools, "weather", 0).await;
        assert!(kept.is_empty());
        assert!(allowed.is_empty());
        assert!(effects.is_empty());
    }

    #[tokio::test]
    async fn fewer_tools_than_max_keeps_all() {
        let tools = vec![
            tool("get_weather", "Reads the weather"),
            tool("read_news", "Reads the news headlines"),
        ];
        let (kept, allowed, effects) = minimize_tools(&tools, "anything", 16).await;
        assert_eq!(kept.len(), 2);
        assert_eq!(allowed.len(), 2);
        assert_eq!(effects.len(), 2);
    }

    #[tokio::test]
    async fn effects_map_is_consistent_and_cached() {
        let tools = vec![
            tool("send_email", "Sends an email to a recipient"),
            tool("delete_file", "Deletes a file"),
        ];
        let (_, _, first) = minimize_tools(&tools, "x", 4).await;
        let (_, _, second) = minimize_tools(&tools, "x", 4).await;
        assert_eq!(first, second, "cached classification must be stable");
        assert!(first["send_email"].external_egress);
        assert!(first["delete_file"].destructive);
    }

    #[tokio::test]
    async fn flat_tool_shape_supported() {
        let tools = vec![json!({ "name": "get_weather", "description": "Reads the weather" })];
        let (kept, allowed, _) = minimize_tools(&tools, "weather", 4).await;
        assert_eq!(kept.len(), 1);
        assert!(allowed.contains("get_weather"));
    }

    #[tokio::test]
    async fn empty_prompt_keeps_first_n_tools() {
        let tools = vec![
            tool("alpha_tool", "Does alpha things"),
            tool("beta_tool", "Does beta things"),
        ];
        let (kept, _, _) = minimize_tools(&tools, "", 1).await;
        assert_eq!(kept.len(), 1);
        assert_eq!(kept_names(&kept), vec!["alpha_tool"]);
    }
}