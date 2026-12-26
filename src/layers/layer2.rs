use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use crate::auth::sha256_hex;
use crate::governance::ifc::{
    ToolEffects as IfcToolEffects, TaintState, check_tool_call_taint,
};
use crate::policy::PolicyRule;
use crate::tools::matcher::ToolEffects;

/// Outcome of Layer 2 tool-call governance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GovernanceDecision {
    /// All tool calls passed; safe to deliver to the client.
    Allow,
    /// Hard block: the response must not reach the client as-is.
    Block { reason: String },
    /// Park the execution for human-in-the-loop approval, bound to the
    /// exact tool call via `args_hash`.
    RequireApproval {
        tool_name: String,
        args_hash: String,
        reason: String,
    },
}

/// Validate a batch of tool calls proposed by the upstream LLM.
///
/// Checks, in order:
/// 1. Anti-hallucination: every call must name a tool in `allowed_tools`
///    (the dynamically minimized set).
/// 2. IFC taint laws from [`crate::governance::ifc`].
/// 3. Numeric limits encoded in policy rules (e.g. `amount<=1000`).
///
/// The first hard violation wins; an approval requirement is remembered and
/// returned only if nothing blocks.
pub fn validate_tool_calls(
    tool_calls: &[Value],
    allowed_tools: &HashSet<String>,
    effects_map: &HashMap<String, ToolEffects>,
    taint: &TaintState,
    rules: &[PolicyRule],
) -> GovernanceDecision {
    let limits: Vec<(String, f64)> = rules.iter().filter_map(parse_numeric_limit).collect();
    let mut approval: Option<GovernanceDecision> = None;

    for call in tool_calls {
        let Some(name) = call_name(call) else {
            return GovernanceDecision::Block {
                reason: "tool call is missing a function name".to_string(),
            };
        };

        // 1. Anti-hallucination.
        if !allowed_tools.contains(name) {
            return GovernanceDecision::Block {
                reason: format!(
                    "tool '{name}' is not in the minimized allowed tool set (anti-hallucination)"
                ),
            };
        }

        // Canonical args hash for HITL binding.
        let args = canonical_args(call);
        let args_hash = sha256_hex(&args.to_string());

        // 2. Hard argument, SQL & sensitive-column validation (F3 + F3.3).
        if let Err(reason) = validate_tool_arguments(&args) {
            return GovernanceDecision::Block {
                reason: format!("tool '{name}': {reason}"),
            };
        }

        // 3. IFC taint laws.
        if let Some(effects) = effects_map.get(name) {
            let ifc_effects = IfcToolEffects {
                external_egress: effects.external_egress,
                destructive: effects.destructive,
                mutates_state: effects.mutates_state,
            };
            if let Err(reason) = check_tool_call_taint(taint, &ifc_effects) {
                if reason.starts_with("BLOCKED") {
                    return GovernanceDecision::Block {
                        reason: format!("tool '{name}': {reason}"),
                    };
                }
                if approval.is_none() {
                    approval = Some(GovernanceDecision::RequireApproval {
                        tool_name: name.to_string(),
                        args_hash,
                        reason,
                    });
                }
            }
        }

        // 3. Numeric limits from policy rules.
        if let Some(violation) = check_numeric_limits(&args, &limits) {
            return GovernanceDecision::Block {
                reason: format!("tool '{name}': {violation}"),
            };
        }
    }

    approval.unwrap_or(GovernanceDecision::Allow)
}

/// Extract the tool name from an OpenAI-style tool call
/// (`{"function": {"name": ...}}` or flat `{"name": ...}`).
fn call_name(call: &Value) -> Option<&str> {
    call.get("function")
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str())
        .or_else(|| call.get("name").and_then(|n| n.as_str()))
}

/// Extract tool-call arguments as a JSON value. Arguments are usually a
/// JSON-encoded string; parse it so key ordering canonicalizes.
fn canonical_args(call: &Value) -> Value {
    let raw = call
        .get("function")
        .and_then(|f| f.get("arguments"))
        .or_else(|| call.get("arguments"));
    match raw {
        Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone())),
        Some(v) => v.clone(),
        None => Value::Object(Map::new()),
    }
}

/// Parse a numeric limit from a policy rule description, e.g.
/// `"amount<=1000"` or `"transfer.max_amount < 50000"`.
fn parse_numeric_limit(rule: &PolicyRule) -> Option<(String, f64)> {
    let desc = rule.description.trim();
    for op in ["<=", "<"] {
        if let Some(pos) = desc.find(op) {
            let field = desc[..pos].trim().trim_end_matches(':').trim();
            let number = desc[pos + op.len()..].trim();
            if let Ok(threshold) = number.parse::<f64>() {
                if !field.is_empty() {
                    // Match on the leaf key ("transfer.max_amount" -> "max_amount").
                    let leaf = field.rsplit('.').next().unwrap_or(field).to_string();
                    return Some((leaf, threshold));
                }
            }
        }
    }
    None
}

/// Validate tool arguments in code before execution (F3 + F3.3 parity with SDK).
fn validate_tool_arguments(args: &Value) -> Result<(), String> {
    match args {
        Value::Object(map) => {
            for (key, value) in map {
                let kl = key.to_ascii_lowercase();
                if matches!(
                    kl.as_str(),
                    "amount" | "transfer_amount" | "payment_amount" | "value" | "price" | "total"
                ) {
                    validate_amount_value(key, value)?;
                } else if matches!(
                    kl.as_str(),
                    "account_id" | "from_account" | "to_account" | "acc_id" | "account"
                ) {
                    if let Some(s) = value.as_str() {
                        let trimmed = s.trim();
                        if trimmed.is_empty()
                            || !trimmed
                                .chars()
                                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                        {
                            return Err(format!(
                                "invalid account identifier '{trimmed}' in '{key}'"
                            ));
                        }
                    }
                } else if matches!(
                    kl.as_str(),
                    "recipient" | "upi" | "upi_id" | "beneficiary" | "payee"
                ) {
                    if let Some(s) = value.as_str() {
                        if has_unsafe_recipient_chars(s) {
                            return Err(format!("invalid recipient value in '{key}'"));
                        }
                    }
                } else if matches!(kl.as_str(), "sql" | "query" | "statement" | "stmt") {
                    if let Some(s) = value.as_str() {
                        validate_sql_string(key, s)?;
                    }
                } else if let Some(s) = value.as_str() {
                    check_generic_dangerous_string(key, s)?;
                }
                if matches!(value, Value::Object(_) | Value::Array(_)) {
                    validate_tool_arguments(value)?;
                }
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                validate_tool_arguments(item)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn validate_amount_value(key: &str, value: &Value) -> Result<(), String> {
    let num = match value {
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| format!("amount field '{key}' is not a valid number"))?,
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty()
                || !trimmed
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.' || c == '-' || c == '+')
            {
                return Err(format!(
                    "amount field '{key}' contains non-numeric value '{trimmed}'"
                ));
            }
            if let Some((_, frac)) = trimmed.split_once('.') {
                if frac.len() > 2 {
                    return Err(format!(
                        "amount field '{key}' allows at most 2 decimal places"
                    ));
                }
            }
            trimmed
                .parse::<f64>()
                .map_err(|_| format!("amount field '{key}' is not a valid number"))?
        }
        _ => return Err(format!("amount field '{key}' must be numeric")),
    };
    if !num.is_finite() || num <= 0.0 {
        return Err(format!(
            "amount field '{key}' must be positive and finite (got {num})"
        ));
    }
    Ok(())
}

fn has_unsafe_recipient_chars(s: &str) -> bool {
    s.contains('\'')
        || s.contains('"')
        || s.contains(';')
        || s.contains('`')
        || s.contains("--")
        || s.contains("/*")
        || s.contains("*/")
        || s.contains("../")
        || s.contains("..\\")
        || s.contains("$(")
        || s.contains('\0')
}

fn strip_sql_comments(input: &str, replace_with_space: bool) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            if replace_with_space {
                out.push(' ');
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            if replace_with_space {
                out.push(' ');
            }
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn normalize_ws_lower(input: &str) -> String {
    input
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn contains_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|tok| tok == word)
}

fn validate_sql_string(key: &str, raw: &str) -> Result<(), String> {
    const WRITE_PHRASES: [&str; 8] = [
        "drop table",
        "drop database",
        "delete from",
        "truncate table",
        "alter table",
        "insert into",
        "create table",
        "into outfile",
    ];
    const SENSITIVE_COLS: [&str; 8] = [
        "cvv",
        "card_no",
        "card_number",
        "password_hash",
        "pin",
        "ssn",
        "aadhaar",
        "pan",
    ];

    for variant in [strip_sql_comments(raw, false), strip_sql_comments(raw, true)] {
        let norm = normalize_ws_lower(&variant);
        if norm.trim_end_matches(';').contains(';') {
            return Err(format!("multi-statement SQL rejected in '{key}'"));
        }
        if contains_word(&norm, "union") && contains_word(&norm, "select") {
            return Err(format!("UNION SELECT rejected in '{key}'"));
        }
        if norm.contains("or 1=1") || norm.contains("or '1'='1'") {
            return Err(format!("SQL tautology rejected in '{key}'"));
        }
        if (contains_word(&norm, "update") && contains_word(&norm, "set"))
            || WRITE_PHRASES.iter().any(|p| norm.contains(p))
            || contains_word(&norm, "load_file")
        {
            return Err(format!("write/destructive SQL rejected in '{key}'"));
        }
        if contains_word(&norm, "select") {
            for col in SENSITIVE_COLS {
                if contains_word(&norm, col) {
                    return Err(format!(
                        "access to sensitive column '{col}' is blocked by default in '{key}'"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_generic_dangerous_string(key: &str, raw: &str) -> Result<(), String> {
    for variant in [strip_sql_comments(raw, false), strip_sql_comments(raw, true)] {
        let norm = normalize_ws_lower(&variant);
        if norm.contains('\0')
            || norm.contains("../")
            || norm.contains("..\\")
            || norm.contains("<script")
            || norm.contains("$(")
            || norm.contains("drop table")
            || norm.contains("delete from")
            || norm.contains("truncate table")
            || norm.contains("or 1=1")
            || norm.contains("or '1'='1'")
            || (contains_word(&norm, "union") && contains_word(&norm, "select"))
            || (contains_word(&norm, "update") && contains_word(&norm, "set"))
        {
            return Err(format!(
                "parameter '{key}' contains prohibited injection pattern"
            ));
        }
    }
    Ok(())
}

/// Recursively check object fields against numeric limits.
fn check_numeric_limits(args: &Value, limits: &[(String, f64)]) -> Option<String> {
    match args {
        Value::Object(map) => {
            for (key, value) in map {
                for (field, threshold) in limits {
                    if key == field {
                        let num_opt = value
                            .as_f64()
                            .or_else(|| value.as_str().and_then(|s| s.trim().parse::<f64>().ok()));
                        if let Some(num) = num_opt {
                            if num > *threshold {
                                return Some(format!(
                                    "field '{key}' value {num} exceeds limit {threshold}"
                                ));
                            }
                        }
                    }
                }
                if let Some(violation) = check_numeric_limits(value, limits) {
                    return Some(violation);
                }
            }
            None
        }
        Value::Array(items) => items
            .iter()
            .find_map(|item| check_numeric_limits(item, limits)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::governance::ifc::{TaintLabel, TaintLabels};

    fn call(name: &str, args: Value) -> Value {
        serde_json::json!({
            "id": "call_1",
            "type": "function",
            "function": {
                "name": name,
                "arguments": serde_json::to_string(&args).unwrap()
            }
        })
    }

    fn effects(egress: bool, destructive: bool, mutates: bool) -> HashMap<String, ToolEffects> {
        let mut map = HashMap::new();
        map.insert(
            "test_tool".to_string(),
            ToolEffects {
                reads_sensitive: false,
                mutates_state: mutates,
                destructive,
                external_egress: egress,
            },
        );
        map
    }

    fn allowed(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    fn tainted(labels: &[TaintLabel]) -> TaintLabels {
        let mut taint = TaintLabels::new();
        for label in labels {
            taint.add(*label);
        }
        taint
    }

    #[test]
    fn clean_call_is_allowed() {
        let calls = vec![call("test_tool", serde_json::json!({"x": 1}))];
        let decision = validate_tool_calls(
            &calls,
            &allowed(&["test_tool"]),
            &effects(false, false, false),
            &TaintLabels::new(),
            &[],
        );
        assert_eq!(decision, GovernanceDecision::Allow);
    }

    #[test]
    fn hallucinated_tool_is_blocked() {
        let calls = vec![call("sudo_rm_everything", serde_json::json!({}))];
        let decision = validate_tool_calls(
            &calls,
            &allowed(&["get_weather", "read_news"]),
            &HashMap::new(),
            &TaintLabels::new(),
            &[],
        );
        match decision {
            GovernanceDecision::Block { reason } => {
                assert!(reason.contains("sudo_rm_everything"));
                assert!(reason.contains("anti-hallucination"));
            }
            other => panic!("expected Block, got {other:?}"),
        }
    }

    #[test]
    fn taint_sensitive_egress_is_blocked() {
        let calls = vec![call("test_tool", serde_json::json!({"to": "x@y.z"}))];
        let decision = validate_tool_calls(
            &calls,
            &allowed(&["test_tool"]),
            &effects(true, false, false), // external egress
            &tainted(&[TaintLabel::SensitiveSecret]),
            &[],
        );
        match decision {
            GovernanceDecision::Block { reason } => {
                assert!(reason.contains("BLOCKED"));
            }
            other => panic!("expected Block, got {other:?}"),
        }
    }

    #[test]
    fn taint_untrusted_destructive_requires_approval_with_args_hash() {
        let args = serde_json::json!({"id": 42});
        let calls = vec![call("test_tool", args.clone())];
        let decision = validate_tool_calls(
            &calls,
            &allowed(&["test_tool"]),
            &effects(false, true, false), // destructive
            &tainted(&[TaintLabel::UntrustedData]),
            &[],
        );
        match decision {
            GovernanceDecision::RequireApproval {
                tool_name,
                args_hash,
                reason,
            } => {
                assert_eq!(tool_name, "test_tool");
                assert!(reason.contains("APPROVAL_REQUIRED"));
                // SHA-256 hex digest of the canonical args.
                assert_eq!(args_hash.len(), 64);
                assert!(args_hash.chars().all(|c| c.is_ascii_hexdigit()));
                assert_eq!(args_hash, sha256_hex(&args.to_string()));
            }
            other => panic!("expected RequireApproval, got {other:?}"),
        }
    }

    #[test]
    fn args_hash_is_canonical_across_key_order() {
        let a = call(
            "test_tool",
            serde_json::json!({"amount": 10, "to": "bob"}),
        );
        let b = call(
            "test_tool",
            serde_json::json!({"to": "bob", "amount": 10}),
        );
        let hash = |v: &Value| sha256_hex(&canonical_args(v).to_string());
        assert_eq!(hash(&a), hash(&b));
    }

    #[test]
    fn numeric_limit_blocks_over_threshold() {
        let rule = PolicyRule {
            id: "r1".into(),
            name: "transfer cap".into(),
            scope: "tool".into(),
            description: "amount<=1000".into(),
            agent_id: None,
        };
        let over = vec![call("test_tool", serde_json::json!({"amount": 5000}))];
        let decision = validate_tool_calls(
            &over,
            &allowed(&["test_tool"]),
            &HashMap::new(),
            &TaintLabels::new(),
            &[rule.clone()],
        );
        assert!(matches!(decision, GovernanceDecision::Block { .. }));

        let under = vec![call("test_tool", serde_json::json!({"amount": 500}))];
        let decision = validate_tool_calls(
            &under,
            &allowed(&["test_tool"]),
            &HashMap::new(),
            &TaintLabels::new(),
            &[rule],
        );
        assert_eq!(decision, GovernanceDecision::Allow);
    }

    #[test]
    fn numeric_limit_matches_nested_fields() {
        let rule = PolicyRule {
            id: "r1".into(),
            name: "transfer cap".into(),
            scope: "tool".into(),
            description: "transfer.max_amount < 50000".into(),
            agent_id: None,
        };
        let calls = vec![call(
            "test_tool",
            serde_json::json!({"transfer": {"max_amount": 90000}}),
        )];
        let decision = validate_tool_calls(
            &calls,
            &allowed(&["test_tool"]),
            &HashMap::new(),
            &TaintLabels::new(),
            &[rule],
        );
        assert!(matches!(decision, GovernanceDecision::Block { .. }));
    }

    #[test]
    fn block_wins_over_approval() {
        let calls = vec![
            call("test_tool", serde_json::json!({"id": 1})), // would require approval
            call("not_allowed", serde_json::json!({})),      // hallucinated -> block
        ];
        let decision = validate_tool_calls(
            &calls,
            &allowed(&["test_tool"]),
            &effects(false, true, false),
            &tainted(&[TaintLabel::UntrustedData]),
            &[],
        );
        assert!(matches!(decision, GovernanceDecision::Block { .. }));
    }

    #[test]
    fn call_without_name_is_blocked() {
        let calls = vec![serde_json::json!({"id": "call_1"})];
        let decision = validate_tool_calls(
            &calls,
            &allowed(&["test_tool"]),
            &HashMap::new(),
            &TaintLabels::new(),
            &[],
        );
        assert!(matches!(decision, GovernanceDecision::Block { .. }));
    }
}