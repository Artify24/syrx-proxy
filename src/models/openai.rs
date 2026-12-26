use serde::{Deserialize, Serialize};

/// OpenAI-compatible chat completion request.
///
/// Unknown fields are preserved in [`ChatRequest::extra`] and [`Message::extra`]
/// so the proxy can round-trip payloads it does not fully understand.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// A chat message. `content` may be a plain string or an array of
/// content parts (e.g. `{"type": "text", "text": "..."}`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Message {
    pub role: String,
    pub content: serde_json::Value,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Extract the plain text of a message, handling both string content and
/// arrays of content parts. Non-text parts are skipped.
pub fn message_text(msg: &Message) -> String {
    match &msg.content {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part.get("text"))
            .filter_map(|t| t.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> ChatRequest {
        serde_json::from_str(json).expect("valid ChatRequest")
    }

    #[test]
    fn parses_minimal_request() {
        let req = parse(
            r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(req.model, "gpt-4o");
        assert_eq!(req.messages.len(), 1);
        assert_eq!(message_text(&req.messages[0]), "hi");
        assert_eq!(req.stream, None);
        assert!(req.tools.is_none());
        assert!(req.user.is_none());
    }

    #[test]
    fn parses_full_request_with_unknown_fields() {
        let req = parse(
            r#"{
                "model": "llama-3.3-70b",
                "messages": [
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]},
                    {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function"}]},
                    {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "sunny"}
                ],
                "stream": true,
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "user": "user-42",
                "temperature": 0.7,
                "future_field": {"nested": true}
            }"#,
        );
        assert_eq!(req.model, "llama-3.3-70b");
        assert_eq!(req.stream, Some(true));
        assert_eq!(req.user.as_deref(), Some("user-42"));
        assert!(req.tools.as_ref().unwrap().len() == 1);
        assert_eq!(req.messages.len(), 4);
        // Unknown fields preserved.
        assert_eq!(req.extra["temperature"], 0.7);
        assert_eq!(req.extra["future_field"]["nested"], true);
        assert_eq!(req.messages[1].extra.get("role").is_none(), true);
        // Tool call round-trip fields.
        assert!(req.messages[2].tool_calls.is_some());
        assert_eq!(req.messages[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(req.messages[3].name.as_deref(), Some("get_weather"));
    }

    #[test]
    fn message_text_handles_string_content() {
        let msg: Message = serde_json::from_str(
            r#"{"role":"user","content":"plain string"}"#,
        )
        .unwrap();
        assert_eq!(message_text(&msg), "plain string");
    }

    #[test]
    fn message_text_handles_content_part_array() {
        let msg: Message = serde_json::from_str(
            r#"{"role":"user","content":[
                {"type":"text","text":"first"},
                {"type":"image_url","image_url":{"url":"http://x/a.png"}},
                {"type":"text","text":"second"}
            ]}"#,
        )
        .unwrap();
        assert_eq!(message_text(&msg), "first\nsecond");
    }

    #[test]
    fn message_text_handles_null_and_other_content() {
        let null: Message =
            serde_json::from_str(r#"{"role":"assistant","content":null}"#).unwrap();
        assert_eq!(message_text(&null), "");

        let num: Message =
            serde_json::from_str(r#"{"role":"assistant","content":42}"#).unwrap();
        assert_eq!(message_text(&num), "");
    }

    #[test]
    fn round_trips_via_serialize() {
        let req = parse(
            r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"temperature":0.2}"#,
        );
        let value = serde_json::to_value(&req).unwrap();
        assert_eq!(value["model"], "gpt-4o");
        assert_eq!(value["messages"][0]["content"], "hi");
        // Flattened unknown fields survive serialization.
        assert_eq!(value["temperature"], 0.2);
    }
}