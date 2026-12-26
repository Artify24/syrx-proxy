use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

/// Errors surfaced by the proxy as JSON HTTP responses.
#[derive(Debug, thiserror::Error)]
pub enum ProxyError {
    #[error("unauthorized: {0}")]
    Unauthorized(String),

    #[error("forbidden: {reason}")]
    Forbidden {
        code: String,
        outcome: String,
        execution_id: String,
        reason: String,
    },

    #[error("parked pending approval: {reason}")]
    Parked {
        execution_id: String,
        approval_id: String,
        expires_at: String,
        reason: String,
    },

    #[error("rate limited: {0}")]
    RateLimited(String),

    #[error("bad request: {0}")]
    BadRequest(String),

    #[error("model unavailable: {0}")]
    ModelUnavailable(String),

    #[error("upstream error: {0}")]
    Upstream(String),

    #[error("internal error: {0}")]
    Internal(String),
}

impl IntoResponse for ProxyError {
    fn into_response(self) -> Response {
        let (status, body) = match self {
            ProxyError::Unauthorized(message) => (
                StatusCode::UNAUTHORIZED,
                serde_json::json!({
                    "error": { "code": "UNAUTHORIZED", "message": message },
                }),
            ),
            ProxyError::Forbidden {
                code,
                outcome,
                execution_id,
                reason,
            } => (
                StatusCode::FORBIDDEN,
                serde_json::json!({
                    "error": { "code": code, "message": reason },
                    "outcome": outcome,
                    "execution_id": execution_id,
                }),
            ),
            ProxyError::Parked {
                execution_id,
                approval_id,
                expires_at,
                reason,
            } => (
                StatusCode::ACCEPTED,
                serde_json::json!({
                    "status": "PARKED",
                    "outcome": "APPROVAL_REQUIRED",
                    "execution_id": execution_id,
                    "approval_id": approval_id,
                    "expires_at": expires_at,
                    "reason": reason,
                }),
            ),
            ProxyError::RateLimited(message) => (
                StatusCode::TOO_MANY_REQUESTS,
                serde_json::json!({
                    "error": { "code": "RATE_LIMITED", "message": message },
                }),
            ),
            ProxyError::BadRequest(message) => (
                StatusCode::BAD_REQUEST,
                serde_json::json!({
                    "error": { "code": "BAD_REQUEST", "message": message },
                }),
            ),
            ProxyError::ModelUnavailable(message) => (
                StatusCode::SERVICE_UNAVAILABLE,
                serde_json::json!({
                    "error": { "code": "MODEL_UNAVAILABLE", "message": message },
                }),
            ),
            ProxyError::Upstream(message) => (
                StatusCode::BAD_GATEWAY,
                serde_json::json!({
                    "error": { "code": "UPSTREAM_ERROR", "message": message },
                }),
            ),
            ProxyError::Internal(message) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({
                    "error": { "code": "INTERNAL_ERROR", "message": message },
                }),
            ),
        };

        (status, axum::Json(body)).into_response()
    }
}

impl From<reqwest::Error> for ProxyError {
    fn from(err: reqwest::Error) -> Self {
        tracing::error!(error = %err, "upstream request failed");
        ProxyError::Upstream(err.to_string())
    }
}

impl From<axum::Error> for ProxyError {
    fn from(err: axum::Error) -> Self {
        tracing::error!(error = %err, "response body error");
        ProxyError::Upstream(err.to_string())
    }
}

impl From<std::io::Error> for ProxyError {
    fn from(err: std::io::Error) -> Self {
        tracing::error!(error = %err, "io error");
        ProxyError::Internal(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn body_json(err: ProxyError) -> serde_json::Value {
        let response = err.into_response();
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn unauthorized_maps_to_401_json() {
        let err = ProxyError::Unauthorized("missing bearer token".into());
        let response = err.into_response();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["code"], "UNAUTHORIZED");
        assert_eq!(json["error"]["message"], "missing bearer token");
    }

    #[tokio::test]
    async fn parked_maps_to_202_approval_required() {
        let body = body_json(ProxyError::Parked {
            execution_id: "exec-1".into(),
            approval_id: "apr-1".into(),
            expires_at: "2026-12-23T00:00:00Z".into(),
            reason: "policy hold".into(),
        })
        .await;
        assert_eq!(body["status"], "PARKED");
        assert_eq!(body["outcome"], "APPROVAL_REQUIRED");
        assert_eq!(body["execution_id"], "exec-1");
        assert_eq!(body["approval_id"], "apr-1");
    }

    #[tokio::test]
    async fn forbidden_maps_to_403() {
        let err = ProxyError::Forbidden {
            code: "POLICY_DENIED".into(),
            outcome: "DENIED".into(),
            execution_id: "exec-2".into(),
            reason: "blocked by policy".into(),
        };
        let response = err.into_response();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["code"], "POLICY_DENIED");
    }

    #[tokio::test]
    async fn other_variants_map_to_expected_statuses() {
        let cases = vec![
            (ProxyError::RateLimited("x".into()), StatusCode::TOO_MANY_REQUESTS),
            (ProxyError::BadRequest("x".into()), StatusCode::BAD_REQUEST),
            (
                ProxyError::ModelUnavailable("x".into()),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (ProxyError::Upstream("x".into()), StatusCode::BAD_GATEWAY),
            (ProxyError::Internal("x".into()), StatusCode::INTERNAL_SERVER_ERROR),
        ];
        for (err, expected) in cases {
            let response = err.into_response();
            assert_eq!(response.status(), expected);
        }
    }
}
