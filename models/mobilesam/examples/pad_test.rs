//! Minimal check: is `Tensor::pad` correct on the wgpu backend vs NdArray?
//! Run: `cargo run -p mobilesam --example pad_test --features wgpu --release`

use burn::tensor::ops::PadMode;
use burn::tensor::{backend::Backend, Tensor};

fn run<B: Backend>() -> Vec<f32> {
    let dev = B::Device::default();
    let n = 1 * 3 * 4 * 2;
    let data: Vec<f32> = (0..n).map(|i| (i + 1) as f32).collect();
    let t = Tensor::<B, 1>::from_floats(data.as_slice(), &dev).reshape([1, 3, 4, 2]);
    // pad dims 1 and 2 by (0,5) at the end, like the encoder's window padding.
    let p = t.pad([(0, 0), (0, 5), (0, 5), (0, 0)], PadMode::Constant(0.0));
    p.into_data().to_vec::<f32>().unwrap()
}

fn main() {
    let nd = run::<burn::backend::NdArray>();
    let wg = run::<burn::backend::wgpu::Wgpu>();
    let d = nd
        .iter()
        .zip(&wg)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("pad: nd len {}, wg len {}, max|diff|={d}", nd.len(), wg.len());
    println!("nd first 24: {:?}", &nd[..24.min(nd.len())]);
    println!("wg first 24: {:?}", &wg[..24.min(wg.len())]);
}
