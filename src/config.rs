use std::env;

/// Proxy configuration loaded from environment variables with defaults.
#[derive(Debug, Clone)]
pub struct Config {
    pub host: String,
    pub port: u16,
    pub backend_url: String,
    pub model_server_url: String,
    pub default_upstream_url: String,
    pub max_input_chars: usize,
    pub kev_window_chars: usize,
    pub kev_window_stride: usize,
    pub kev_max_concurrency: usize,
    pub kev_prompt_threshold: f64,
    pub kev_output_threshold: f64,
    pub max_tool_calls_per_minute: u64,
    pub default_mode: String,
    pub enforce_fail_closed: bool,
    pub policy_poll_seconds: u64,
    pub auth_cache_ttl_seconds: u64,
}

impl Config {
    /// Load configuration from environment variables (loading `.env` first if
    /// present without overriding already-set variables), falling back to defaults.
    pub fn from_env() -> Self {
        load_dotenv_if_present();
        Self {
            host: env_string("AEGIS_HOST", "0.0.0.0"),
            port: env_parse("AEGIS_PORT", 8787),
            backend_url: env_string("AEGIS_BACKEND_URL", "http://127.0.0.1:8000"),
            model_server_url: env_string(
                "AEGIS_MODEL_SERVER_URL",
                "http://127.0.0.1:8089",
            ),
            default_upstream_url: env_string(
                "AEGIS_DEFAULT_UPSTREAM_URL",
                "https://api.openai.com/v1",
            ),
            max_input_chars: env_parse("AEGIS_MAX_INPUT_CHARS", 32000),
            kev_window_chars: env_parse("AEGIS_KEV_WINDOW_CHARS", 1800),
            kev_window_stride: env_parse("AEGIS_KEV_WINDOW_STRIDE", 1400),
            kev_max_concurrency: env_parse("AEGIS_KEV_MAX_CONCURRENCY", 2),
            kev_prompt_threshold: env_parse("AEGIS_KEV_PROMPT_THRESHOLD", 0.68),
            kev_output_threshold: env_parse("AEGIS_KEV_OUTPUT_THRESHOLD", 0.50),
            max_tool_calls_per_minute: env_parse("AEGIS_MAX_TOOL_CALLS_PER_MIN", 20),
            default_mode: normalize_mode(&env_string("AEGIS_MODE", "enforce"))
                .unwrap_or("enforce")
                .to_string(),
            enforce_fail_closed: true,
            policy_poll_seconds: 20,
            auth_cache_ttl_seconds: 45,
        }
    }

    /// Socket address string for binding the listener.
    pub fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

/// Normalize proxy enforcement mode strictly (`"enforce"` or `"monitor"`).
/// Accepts `"monitoring"` as an alias for `"monitor"` for parity with the Python SDK.
pub fn normalize_mode(raw: &str) -> Result<&'static str, String> {
    let norm = raw.trim().to_ascii_lowercase();
    if norm.is_empty() || norm == "enforce" {
        Ok("enforce")
    } else if norm == "monitor" || norm == "monitoring" {
        Ok("monitor")
    } else {
        Err(format!(
            "unsupported Aegis mode '{raw}'. Supported modes: 'enforce', 'monitor'"
        ))
    }
}

fn load_dotenv_if_present() {
    let Ok(contents) = std::fs::read_to_string(".env") else {
        return;
    };
    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim().trim_matches('"').trim_matches('\'');
        if !key.is_empty() && env::var_os(key).is_none() {
            // SAFETY: called once at startup inside `Config::from_env()` before
            // spawning worker threads.
            unsafe {
                env::set_var(key, val);
            }
        }
    }
}

fn env_string(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.to_string())
}

fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> T {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<T>().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_applied() {
        let cfg = Config::from_env();
        // Without env vars set (test harness guarantees none of the AEGIS_*
        // vars are exported for this project) the defaults must hold.
        assert_eq!(cfg.default_upstream_url, "https://api.openai.com/v1");
        assert_eq!(cfg.max_input_chars, 32000);
        assert_eq!(cfg.kev_window_chars, 1800);
        assert_eq!(cfg.kev_window_stride, 1400);
        assert_eq!(cfg.kev_max_concurrency, 4);
        assert!(cfg.enforce_fail_closed);
        assert_eq!(cfg.policy_poll_seconds, 20);
        assert_eq!(cfg.auth_cache_ttl_seconds, 45);
        assert!(cfg.bind_addr().ends_with(&format!("{}", cfg.port)));
    }
}
