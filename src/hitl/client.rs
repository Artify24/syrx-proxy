use serde_json::Value;

use crate::error::ProxyError;

/// Client for the Aegis control-plane HITL approval endpoints.
#[derive(Clone)]
pub struct HitlClient {
    http: reqwest::Client,
    backend_url: String,
}

impl HitlClient {
    pub fn new(http: reqwest::Client, backend_url: String) -> Self {
        Self {
            http,
            backend_url: backend_url.trim_end_matches('/').to_string(),
        }
    }

    /// Create an approval ticket on the backend.
    pub async fn create_approval(
        &self,
        sdk_token: &str,
        payload: &Value,
    ) -> Result<Value, ProxyError> {
        let url = format!("{}/api/sdk/approvals", self.backend_url);
        let resp = self
            .http
            .post(&url)
            .bearer_auth(sdk_token)
            .json(payload)
            .send()
            .await?;

        if !resp.status().is_success() {
            return Err(ProxyError::Internal(format!(
                "create_approval failed with HTTP {}",
                resp.status()
            )));
        }
        resp.json::<Value>()
            .await
            .map_err(|e| ProxyError::Internal(format!("invalid approval response: {e}")))
    }

    /// Fetch the current status (and receipt, if approved) of an approval ticket.
    pub async fn get_approval(
        &self,
        sdk_token: &str,
        execution_id: &str,
    ) -> Result<Value, ProxyError> {
        let url = format!(
            "{}/api/sdk/approvals/{execution_id}",
            self.backend_url
        );
        let resp = self
            .http
            .get(&url)
            .bearer_auth(sdk_token)
            .send()
            .await?;

        if !resp.status().is_success() {
            return Err(ProxyError::Internal(format!(
                "get_approval failed with HTTP {}",
                resp.status()
            )));
        }
        resp.json::<Value>()
            .await
            .map_err(|e| ProxyError::Internal(format!("invalid approval status JSON: {e}")))
    }

    /// Cancel a parked approval ticket.
    pub async fn cancel_approval(
        &self,
        sdk_token: &str,
        execution_id: &str,
    ) -> Result<(), ProxyError> {
        let url = format!(
            "{}/api/sdk/approvals/{execution_id}",
            self.backend_url
        );
        let resp = self
            .http
            .delete(&url)
            .bearer_auth(sdk_token)
            .send()
            .await?;

        if !resp.status().is_success() {
            return Err(ProxyError::Internal(format!(
                "cancel_approval failed with HTTP {}",
                resp.status()
            )));
        }
        Ok(())
    }
}
