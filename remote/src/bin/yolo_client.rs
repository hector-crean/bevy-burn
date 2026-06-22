//! burn-remote client: run YOLOv11 detection on a remote compute server.
//!
//! The model runs entirely on the remote device (ops serialized over websocket).
//! This is the routing path for the *heaviest* YOLO weights; the light `yolo11n`
//! stays local + GPU-resident in the Bevy app.
//!
//! Start a server:  `cargo run -p remote --bin server --release -- 3000`
//! Then:            `cargo run -p remote --bin yolo_client --release -- 3000 [image.png]`

use burn_remote::{RemoteBackend, RemoteDevice};
use yolov11::{detect, YoloConfig, YoloVariant};

fn main() {
    tracing_subscriber::fmt::init();
    let mut args = std::env::args().skip(1);
    let port: u16 = args.next().and_then(|s| s.parse().ok()).unwrap_or(3000);
    let path = args
        .next()
        .unwrap_or_else(|| "/Users/hectorcrean/rust/bevy-burn/assets/test_field.png".into());

    let img = image::open(&path).expect("open image");
    let url = format!("ws://localhost:{port}");
    println!("connecting to remote compute server at {url} ...");
    let device = RemoteDevice::new(&url);

    // Variant via 3rd arg ("n" | "x" ...); default to the heavy x for the remote demo.
    let variant = args
        .next()
        .and_then(|s| s.parse::<YoloVariant>().ok())
        .unwrap_or(YoloVariant::V11ExtraLarge);
    let config = YoloConfig {
        variant,
        ..Default::default()
    };

    println!("running YOLO ({:?}) remotely (weights upload + forward over the wire)...", config.variant);
    let t = std::time::Instant::now();
    let dets = detect::<RemoteBackend>(&img, &config, &device).expect("detect");
    let dt = t.elapsed();

    println!("remote YOLO: {} detection(s) in {:?}", dets.len(), dt);
    for d in &dets {
        println!(
            "  {} {:.0}%  bbox=({:.0},{:.0})-({:.0},{:.0})",
            d.class_name.as_deref().unwrap_or("?"),
            d.confidence * 100.0,
            d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2
        );
    }
}
