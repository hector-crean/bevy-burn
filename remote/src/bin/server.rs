//! burn-remote compute server (model-agnostic). Runs the real backend; any
//! client (`RemoteBackend`) routes its tensor ops here over websocket.
//!
//! `cargo run -p remote --bin server --release -- 3000`
//!
//! Backend is NdArray (CPU) — correct for every model and dependency-light.
//! To run heavy models on a remote GPU, swap `NdArray` for `burn::backend::Wgpu`
//! / `Cuda` (add the matching `burn` feature) — the rest is unchanged.
use burn::backend::NdArray;

fn main() {
    tracing_subscriber::fmt::init();
    let port: u16 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(3000);
    println!("burn-remote compute server (NdArray) on ws://0.0.0.0:{port}");
    burn_remote::server::start_websocket::<NdArray>(Default::default(), port);
}
