pub mod cache;

use serde::{Deserialize, Serialize};

/// A single policy rule as served by the backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyRule {
    pub id: String,
    pub name: String,
    pub scope: String,
    #[serde(default)]
    pub description: String,
    /// Optional explicit agent target (exact id or trailing `*` wildcard).
    #[serde(default)]
    pub agent_id: Option<String>,
}

/// An atomically-swappable snapshot of a tenant's active policies.
#[derive(Debug, Clone)]
pub struct PolicySnapshot {
    pub policy_hash: String,
    pub rules: Vec<PolicyRule>,
    pub version: u64,
}
