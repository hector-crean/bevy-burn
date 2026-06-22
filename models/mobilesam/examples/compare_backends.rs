//! Isolate the wgpu-backend correctness bug: compare encoder embeddings (and the
//! final mask stats) between NdArray and Wgpu on identical input.
//!
//! Run: `cargo run -p mobilesam --example compare_backends --features wgpu --release`

use burn::backend::NdArray;
use burn::tensor::Tensor;
use mobilesam::{MobileSam, Point};

type Wg = burn::backend::wgpu::Wgpu;

fn vec4<B: burn::tensor::backend::Backend>(t: Tensor<B, 4>) -> Vec<f32> {
    t.into_data().to_vec::<f32>().unwrap()
}

fn stats(label: &str, v: &[f32]) {
    let n = v.len() as f32;
    let mean = v.iter().sum::<f32>() / n;
    let min = v.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    println!("  {label}: len={} mean={mean:.4} min={min:.4} max={max:.4} first4={:?}", v.len(), &v[..4.min(v.len())]);
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/Users/hectorcrean/rust/bevy-burn/assets/test_field.png".into());
    let frame = 640u32;
    let img = image::open(&path).expect("open");
    use image::GenericImageView;
    let (w, h) = img.dimensions();
    let side = w.min(h);
    let rgba = img
        .crop_imm((w - side) / 2, (h - side) / 2, side, side)
        .resize_exact(frame, frame, image::imageops::FilterType::Triangle)
        .to_rgba8();
    let rgba = rgba.as_raw();

    println!("loading both backends...");
    let nd = MobileSam::<NdArray>::new(&Default::default());
    let wg = MobileSam::<Wg>::new(&Default::default());

    println!("=== ENCODER embeddings ===");
    let e_nd = vec4(nd.encode(rgba, frame, frame));
    let e_wg = vec4(wg.encode(rgba, frame, frame));
    stats("ndarray", &e_nd);
    stats("wgpu", &e_wg);
    let maxdiff = e_nd
        .iter()
        .zip(&e_wg)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let meandiff = e_nd
        .iter()
        .zip(&e_wg)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / e_nd.len() as f32;
    println!("  >>> encoder/intermediate max|diff|={maxdiff:.4}  mean|diff|={meandiff:.5}");
    if std::env::var("BISECT").is_ok() {
        return; // bisect mode: only compare encode() output (may be an intermediate)
    }

    // Final masks for reference.
    let pts = [Point { x: 230.0, y: 330.0, positive: true }];
    let m_nd = nd.segment(rgba, frame, frame, &pts).unwrap();
    let m_wg = wg.segment(rgba, frame, frame, &pts).unwrap();
    let fg = |m: &mobilesam::Mask| 100.0 * m.data.iter().filter(|&&v| v > 0).count() as f32 / m.data.len() as f32;
    println!("=== MASKS ===");
    println!("  ndarray:           iou={:.3} fg={:.1}%", m_nd.iou, fg(&m_nd));
    println!("  wgpu:              iou={:.3} fg={:.1}%", m_wg.iou, fg(&m_wg));

    // Cross: feed NdArray (correct) embeddings into the wgpu DECODER. If this is
    // correct, only the encoder is broken on wgpu.
    let nd_emb = nd.encode(rgba, frame, frame).into_data().to_vec::<f32>().unwrap();
    let wg_emb = Tensor::<Wg, 1>::from_floats(nd_emb.as_slice(), &Default::default())
        .reshape([1, 256, 64, 64]);
    let m_cross = wg.decode(wg_emb, &pts, frame, frame).unwrap();
    println!(
        "  nd-emb → wgpu-decode: iou={:.3} fg={:.1}%   (if good → only the ENCODER is broken on wgpu)",
        m_cross.iou,
        fg(&m_cross)
    );
}
