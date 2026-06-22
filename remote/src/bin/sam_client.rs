//! burn-remote client: run MobileSAM on a remote compute server.
//!
//! `RemoteBackend` is a normal Burn backend whose ops are serialized to the
//! server over websocket — so `MobileSam<RemoteBackend>` runs entirely on the
//! remote device. This is the routing path for heavy models; light models stay
//! local + GPU-resident.
//!
//! Start the server first:  `cargo run -p remote --bin server --release -- 3000`
//! Then:                    `cargo run -p remote --bin sam_client --release -- 3000 [image.png]`

use burn_remote::{RemoteBackend, RemoteDevice};
use mobilesam::{MobileSam, Point};

fn main() {
    tracing_subscriber::fmt::init();
    let mut args = std::env::args().skip(1);
    let port: u16 = args.next().and_then(|s| s.parse().ok()).unwrap_or(3000);
    let path = args
        .next()
        .unwrap_or_else(|| "/Users/hectorcrean/rust/bevy-burn/assets/test_field.png".into());

    let frame = 640u32;
    let img = image::open(&path).expect("open image");
    use image::GenericImageView;
    let (w, h) = img.dimensions();
    let side = w.min(h);
    let rgba = img
        .crop_imm((w - side) / 2, (h - side) / 2, side, side)
        .resize_exact(frame, frame, image::imageops::FilterType::Triangle)
        .to_rgba8();

    let url = format!("ws://localhost:{port}");
    println!("connecting to remote compute server at {url} ...");
    let device = RemoteDevice::new(&url);

    println!("loading MobileSAM weights onto the remote device (one-time upload)...");
    let sam = MobileSam::<RemoteBackend>::new(&device);

    let pts = [Point { x: 230.0, y: 330.0, positive: true }];
    println!("segmenting remotely from {} point(s)...", pts.len());
    let t = std::time::Instant::now();
    let mask = sam
        .segment(rgba.as_raw(), frame, frame, &pts)
        .expect("mask");
    let dt = t.elapsed();

    let fg = 100.0 * mask.data.iter().filter(|&&v| v > 0).count() as f32 / mask.data.len() as f32;
    println!(
        "remote mask: iou={:.3}  fg={:.1}%  {}x{}  ({:?} round-trip)",
        mask.iou, fg, mask.width, mask.height, dt
    );
    let _ = image::GrayImage::from_raw(mask.width, mask.height, mask.data)
        .unwrap()
        .save("/tmp/remote_mask.png");
    println!("wrote /tmp/remote_mask.png");
}
