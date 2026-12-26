use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use serde_json::{Map, Value};

/// Recursively sort JSON object keys so canonical serialization matches Python
/// `json.dumps(..., sort_keys=True, separators=(",", ":"))`.
pub fn canonical_json(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = Map::new();
            for k in keys {
                if let Some(v) = map.get(k) {
                    sorted.insert(k.clone(), canonical_value(v));
                }
            }
            serde_json::to_string(&Value::Object(sorted)).unwrap_or_default()
        }
        other => serde_json::to_string(&canonical_value(other)).unwrap_or_default(),
    }
}

fn canonical_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = Map::new();
            for k in keys {
                if let Some(v) = map.get(k) {
                    sorted.insert(k.clone(), canonical_value(v));
                }
            }
            Value::Object(sorted)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonical_value).collect()),
        other => other.clone(),
    }
}

/// Decode a raw/base64/hex Ed25519 32-byte public key.
fn decode_key_bytes(raw: &str) -> Result<[u8; 32], String> {
    let trimmed = raw.trim();
    let bytes = if trimmed.len() == 64 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        hex::decode(trimmed).map_err(|e| format!("invalid hex key: {e}"))?
    } else {
        base64::engine::general_purpose::STANDARD
            .decode(trimmed)
            .or_else(|_| base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(trimmed))
            .map_err(|e| format!("invalid base64 key: {e}"))?
    };
    bytes
        .try_into()
        .map_err(|_| "Ed25519 public key must be 32 bytes".to_string())
}

/// Decode a base64/hex Ed25519 64-byte signature.
fn decode_sig_bytes(raw: &str) -> Result<[u8; 64], String> {
    let trimmed = raw.trim();
    let bytes = if trimmed.len() == 128 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        hex::decode(trimmed).map_err(|e| format!("invalid hex signature: {e}"))?
    } else {
        base64::engine::general_purpose::STANDARD
            .decode(trimmed)
            .or_else(|_| base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(trimmed))
            .map_err(|e| format!("invalid base64 signature: {e}"))?
    };
    bytes
        .try_into()
        .map_err(|_| "Ed25519 signature must be 64 bytes".to_string())
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Verify an Ed25519 approval receipt against the tenant's trusted public keys.
///
/// Expected receipt shape:
/// ```json
/// {
///   "key_id": "prod-k1",
///   "signature": "<base64 or hex 64-byte sig>",
///   "payload": {
///     "tool_name": "...",
///     "args_hash": "...",
///     "expires_at": 1800000000
///   }
/// }
/// ```
pub fn verify_receipt_ed25519(
    receipt: &Value,
    public_keys: &HashMap<String, String>,
) -> Result<(), String> {
    let key_id = receipt
        .get("key_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "receipt missing key_id".to_string())?;
    let sig_raw = receipt
        .get("signature")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "receipt missing signature".to_string())?;
    let payload = receipt
        .get("payload")
        .ok_or_else(|| "receipt missing payload".to_string())?;

    let pub_raw = public_keys
        .get(key_id)
        .ok_or_else(|| format!("unknown receipt key_id '{key_id}'"))?;

    // Expiry check (supports numeric unix seconds).
    if let Some(exp) = payload.get("expires_at").and_then(|v| v.as_u64()) {
        if now_unix() > exp {
            return Err("approval receipt has expired".to_string());
        }
    }

    let key_bytes = decode_key_bytes(pub_raw)?;
    let verifying_key = VerifyingKey::from_bytes(&key_bytes)
        .map_err(|e| format!("invalid Ed25519 public key: {e}"))?;
    let sig_bytes = decode_sig_bytes(sig_raw)?;
    let signature = Signature::from_bytes(&sig_bytes);

    let msg = canonical_json(payload);
    verifying_key
        .verify(msg.as_bytes(), &signature)
        .map_err(|_| "invalid Ed25519 receipt signature".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signer, SigningKey};

    fn signed_receipt(
        signing_key: &SigningKey,
        key_id: &str,
        payload: Value,
    ) -> Value {
        let msg = canonical_json(&payload);
        let sig = signing_key.sign(msg.as_bytes());
        let sig_b64 = base64::engine::general_purpose::STANDARD.encode(sig.to_bytes());
        serde_json::json!({
            "key_id": key_id,
            "signature": sig_b64,
            "payload": payload,
        })
    }

    fn key_map(signing_key: &SigningKey, key_id: &str) -> HashMap<String, String> {
        let pub_b64 = base64::engine::general_purpose::STANDARD
            .encode(signing_key.verifying_key().to_bytes());
        let mut map = HashMap::new();
        map.insert(key_id.to_string(), pub_b64);
        map
    }

    #[test]
    fn valid_receipt_verifies() {
        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let payload = serde_json::json!({
            "tool_name": "delete_user",
            "args_hash": "abc",
            "expires_at": now_unix() + 600,
        });
        let receipt = signed_receipt(&sk, "k1", payload);
        assert!(verify_receipt_ed25519(&receipt, &key_map(&sk, "k1")).is_ok());
    }

    #[test]
    fn wrong_key_is_rejected() {
        let sk1 = SigningKey::from_bytes(&[1u8; 32]);
        let sk2 = SigningKey::from_bytes(&[2u8; 32]);
        let payload = serde_json::json!({
            "tool_name": "delete_user",
            "expires_at": now_unix() + 600,
        });
        let receipt = signed_receipt(&sk1, "k1", payload);
        assert!(verify_receipt_ed25519(&receipt, &key_map(&sk2, "k1")).is_err());
    }

    #[test]
    fn tampered_payload_is_rejected() {
        let sk = SigningKey::from_bytes(&[3u8; 32]);
        let payload = serde_json::json!({
            "tool_name": "read_doc",
            "expires_at": now_unix() + 600,
        });
        let mut receipt = signed_receipt(&sk, "k1", payload);
        receipt["payload"]["tool_name"] = serde_json::json!("drop_table");
        assert!(verify_receipt_ed25519(&receipt, &key_map(&sk, "k1")).is_err());
    }

    #[test]
    fn expired_receipt_is_rejected() {
        let sk = SigningKey::from_bytes(&[4u8; 32]);
        let payload = serde_json::json!({
            "tool_name": "delete_user",
            "expires_at": 1000,
        });
        let receipt = signed_receipt(&sk, "k1", payload);
        let err = verify_receipt_ed25519(&receipt, &key_map(&sk, "k1")).unwrap_err();
        assert!(err.contains("expired"));
    }
}
