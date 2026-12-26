mod auth;
mod config;
mod error;
mod governance;
mod hitl;
mod layers;
mod model_client;
mod models;
mod policy;
mod router;
mod runtime;
mod server;
mod state;
mod telemetry;
mod tools;

use std::sync::Arc;

use config::Config;
use state::AppState;
use tracing_subscriber::{EnvFilter, fmt};

#[tokio::main]
async fn main() -> Result<(), std::io::Error> {
    fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,aegis_proxy=debug")),
        )
        .init();

    let config = Config::from_env();
    let state: Arc<AppState> = AppState::new(config.clone());

    // Background live policy sync for active cached tenants.
    policy::cache::spawn_policy_poller(state.clone());

    let addr = config.bind_addr();
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("aegis-proxy listening on {}", listener.local_addr()?);

    let app = server::build_router((*state).clone());

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await
}

/// Resolve once a Ctrl+C (or SIGTERM on unix) is received.
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => tracing::info!("received Ctrl+C, shutting down"),
        () = terminate => tracing::info!("received SIGTERM, shutting down"),
    }
}
