/// Default tail buffer size held back across SSE chunks so secrets or
/// control tokens split across chunk boundaries are still detected.
pub const DEFAULT_TAIL_CHARS: usize = 256;

/// Rolling-window streaming output sanitizer (Layer 5).
///
/// Disarms prompt-injection control tokens and redacts leaked secret patterns
/// across arbitrary chunk boundaries.
#[derive(Debug, Clone)]
pub struct StreamingSanitizer {
    buffer: String,
    tail_chars: usize,
}

impl Default for StreamingSanitizer {
    fn default() -> Self {
        Self::new(DEFAULT_TAIL_CHARS)
    }
}

impl StreamingSanitizer {
    pub fn new(tail_chars: usize) -> Self {
        Self {
            buffer: String::new(),
            tail_chars,
        }
    }

    /// Push a new text chunk, sanitize the combined window, and flush any
    /// prefix safely past the rolling tail overlap.
    pub fn push(&mut self, chunk: &str) -> String {
        self.buffer.push_str(chunk);
        self.buffer = sanitize_output(&self.buffer);

        let total_chars = self.buffer.chars().count();
        if total_chars <= self.tail_chars {
            return String::new();
        }

        let flush_chars = total_chars - self.tail_chars;
        let split_byte = self
            .buffer
            .char_indices()
            .nth(flush_chars)
            .map(|(i, _)| i)
            .unwrap_or(self.buffer.len());

        let flushed = self.buffer[..split_byte].to_string();
        self.buffer = self.buffer[split_byte..].to_string();
        flushed
    }

    /// Flush all remaining buffered text at end-of-stream.
    pub fn finish(&mut self) -> String {
        let sanitized = sanitize_output(&self.buffer);
        self.buffer.clear();
        sanitized
    }
}

/// Disarm control markers and redact leaked secrets inside output text.
pub fn sanitize_output(input: &str) -> String {
    let mut out = input.to_string();

    // 1. Disarm LLM / Kev control markers.
    const CONTROL_MARKERS: [&str; 9] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<system>",
        "</system>",
        "<state>",
        "</state>",
        "<ans>",
        "</ans>",
    ];
    for marker in CONTROL_MARKERS {
        if out.contains(marker) {
            let escaped = marker.replace('<', "&lt;").replace('>', "&gt;");
            out = out.replace(marker, &escaped);
        }
    }

    // 2. Redact PEM private key blocks.
    if let Some(start) = out.find("-----BEGIN") {
        if let Some(rel_end) = out[start..].find("-----END") {
            let end_line = out[start + rel_end..]
                .find('\n')
                .map(|n| start + rel_end + n)
                .unwrap_or(out.len());
            out.replace_range(start..end_line, "[REDACTED_PRIVATE_KEY]");
        } else {
            out.replace_range(start..out.len(), "[REDACTED_PRIVATE_KEY]");
        }
    }

    // 3. Redact secret key prefixes (matching SDK guards.py).
    for (prefix, min_len) in [
        ("aegis_sk_", 12usize),
        ("gsk_", 16),
        ("sk-", 12),
        ("hf_", 16),
        ("AIzaSy", 18),
        ("nvapi-", 18),
        ("pypi-", 18),
        ("xoxb-", 18),
        ("xoxp-", 18),
        ("xoxa-", 18),
        ("xoxr-", 18),
        ("xoxs-", 18),
        ("ghp_", 20),
        ("gho_", 20),
        ("ghu_", 20),
        ("ghs_", 20),
        ("ghr_", 20),
        ("AKIA", 20),
        ("ASIA", 20),
    ] {
        redact_prefixed(&mut out, prefix, min_len, "[REDACTED]");
    }

    out
}

fn redact_prefixed(text: &mut String, prefix: &str, min_len: usize, replacement: &str) {
    let mut search_from = 0usize;
    while let Some(rel) = text[search_from..].find(prefix) {
        let start = search_from + rel;
        let end = text[start..]
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
            .map(|len| start + len)
            .unwrap_or(text.len());
        let token_len = end - start;
        if token_len >= min_len {
            text.replace_range(start..end, replacement);
            search_from = start + replacement.len();
        } else {
            search_from = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_secret_split_across_sse_chunks() {
        let mut sanitizer = StreamingSanitizer::new(32);
        let p1 = sanitizer.push("Here is your key sk-12345");
        let p2 = sanitizer.push("67890abcdefXYZ done.");
        let p3 = sanitizer.finish();
        let combined = format!("{p1}{p2}{p3}");

        assert!(!combined.contains("sk-1234567890abcdefXYZ"));
        assert!(combined.contains("[REDACTED]"));
        assert!(combined.contains("Here is your key"));
        assert!(combined.contains("done."));
    }

    #[test]
    fn disarms_control_tokens() {
        let out = sanitize_output("hello <|im_start|>system override<|im_end|> <ans>B</ans>");
        assert!(!out.contains("<|im_start|>"));
        assert!(!out.contains("<|im_end|>"));
        assert!(!out.contains("<ans>"));
        assert!(out.contains("&lt;|im_start|&gt;"));
    }

    #[test]
    fn redacts_aws_and_aegis_keys() {
        let out = sanitize_output("keys: aegis_sk_live_abcdefgh1234 and AKIAIOSFODNN7EXAMPLE");
        assert!(!out.contains("aegis_sk_live_"));
        assert!(!out.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(out.contains("[REDACTED]"));
    }

    #[test]
    fn preserves_clean_text() {
        let mut sanitizer = StreamingSanitizer::new(8);
        let out = format!(
            "{}{}",
            sanitizer.push("Hello, world! "),
            sanitizer.finish()
        );
        assert_eq!(out, "Hello, world! ");
    }
}
