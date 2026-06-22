//! Minimal burn-remote round-trip: prove real tensor ops execute on the server.
//! `cargo run -p remote --bin smoke --release -- 3000`
use burn::tensor::{Distribution, Tensor};
use burn_remote::{RemoteBackend, RemoteDevice};

fn main() {
    let port: u16 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(3000);
    let device = RemoteDevice::new(&format!("ws://localhost:{port}"));
    let a = Tensor::<RemoteBackend, 2>::random([64, 128], Distribution::Default, &device);
    let b = Tensor::<RemoteBackend, 2>::random([128, 32], Distribution::Default, &device);
    let c = burn::tensor::activation::relu(a.matmul(b));
    let s: f32 = c.sum().into_scalar();
    println!("smoke: matmul+relu+sum over remote = {s:.4}  (nonzero => round-trip works)");
}
