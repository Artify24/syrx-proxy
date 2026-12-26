use std::sync::Arc;
use std::time::Duration;

use dashmap::DashMap;

use crate::auth::TenantContext;
use crate::config::Config;
use crate::governance::ifc::TaintTracker;
use crate::hitl::client::HitlClient;
use crate::layers::memory::SessionMemory;
use crate::model_client::ModelClient;
use crate::policy::PolicySnapshot;
use crate::router::security::SecurityRouter;
use crate::runtime::budget::RuntimeBudgets;
use crate::runtime::kill_switch::{KillSwitch, LoopBreaker};
use crate::telemetry::{TelemetryEvent, spawn_telemetry_worker};

/// Shared application state cloned into every request handler.
#[derive(Clone)]
pub struct AppState {
    pub config: Config,
    /// HTTP/2 pooled client for backend / upstream traffic.
    pub http_client: reqwest::Client,
    /// Client for the local/remote Kev-0.8B `llama-server`.
    pub model_client: ModelClient,
    /// Security model router (verdict cache + singleflight coalescing).
    pub security_router: Arc<SecurityRouter>,
    /// Control-plane HITL client.
    pub hitl_client: HitlClient,
    /// Per-upstream consecutive-failure counter for circuit breaking.
    pub upstream_failures: DashMap<String, u32>,
    /// Authenticated tenants, keyed by SHA-256 of the API key.
    pub auth_cache: moka::future::Cache<String, Arc<TenantContext>>,
    /// Latest policy snapshot per project, swapped atomically by the poller.
    pub policy_snapshots: DashMap<String, Arc<PolicySnapshot>>,
    /// Per-session message-hash memory for delta scanning.
    pub session_memory: Arc<SessionMemory>,
    /// Per-(workspace, swarm) cross-agent IFC taint tracker.
    pub taint_tracker: Arc<TaintTracker>,
    /// Lock-free runtime budget counters.
    pub budgets: Arc<RuntimeBudgets>,
    /// Tenant / swarm / session kill switches.
    pub kill_switch: Arc<KillSwitch>,
    /// Per-agent prompt repetition loop breaker.
    pub loop_breaker: Arc<LoopBreaker>,
    /// First-seen `(project_id:agent_id)` discovery set.
    pub seen_agents: Arc<DashMap<String, ()>>,
    /// Bounded (4096) non-blocking telemetry channel.
    pub telemetry_tx: tokio::sync::mpsc::Sender<TelemetryEvent>,
}

/// Capacity of the bounded telemetry channel.
pub const TELEMETRY_CHANNEL_CAPACITY: usize = 4096;

impl AppState {
    /// Build the shared state with pooled, HTTP/2-preferring clients.
    pub fn new(config: Config) -> Arc<Self> {
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(32)
            .build()
            .expect("failed to build http_client");

        let model_http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(30))
            .build()
            .expect("failed to build model_client");

        let model_client = ModelClient::from_config(model_http, &config);
        let hitl_client = HitlClient::new(http_client.clone(), config.backend_url.clone());

        let auth_cache = moka::future::Cache::builder()
            .time_to_live(Duration::from_secs(config.auth_cache_ttl_seconds.max(1)))
            .max_capacity(10_000)
            .build();

        let (telemetry_tx, telemetry_rx) =
            tokio::sync::mpsc::channel(TELEMETRY_CHANNEL_CAPACITY);
        spawn_telemetry_worker(
            telemetry_rx,
            http_client.clone(),
            config.backend_url.clone(),
        );

        Arc::new(Self {
            config,
            http_client,
            model_client,
            security_router: Arc::new(SecurityRouter::default()),
            hitl_client,
            upstream_failures: DashMap::new(),
            auth_cache,
            policy_snapshots: DashMap::new(),
            session_memory: Arc::new(SessionMemory::new()),
            taint_tracker: Arc::new(TaintTracker::default()),
            budgets: Arc::new(RuntimeBudgets::new()),
            kill_switch: Arc::new(KillSwitch::new()),
            loop_breaker: Arc::new(LoopBreaker::default()),
            seen_agents: Arc::new(DashMap::new()),
            telemetry_tx,
        })
    }
}
