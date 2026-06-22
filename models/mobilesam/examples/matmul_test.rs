//! Is batched matmul correct on wgpu vs NdArray, at the window-attention batch size?
//! Run: `cargo run -p mobilesam --example matmul_test --features wgpu --release`

use burn::tensor::{backend::Backend, Tensor};

fn run<B: Backend>(batch: usize) -> Vec<f32> {
    let dev = B::Device::default();
    let (m, k, n) = (49usize, 32usize, 49usize);
    let a: Vec<f32> = (0..batch * m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let b: Vec<f32> = (0..batch * k * n).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let ta = Tensor::<B, 1>::from_floats(a.as_slice(), &dev).reshape([batch, m, k]);
    let tb = Tensor::<B, 1>::from_floats(b.as_slice(), &dev).reshape([batch, k, n]);
    ta.matmul(tb).into_data().to_vec::<f32>().unwrap()
}

fn cmp(batch: usize) {
    let nd = run::<burn::backend::NdArray>(batch);
    let wg = run::<burn::backend::wgpu::Wgpu>(batch);
    let d = nd
        .iter()
        .zip(&wg)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("batched matmul batch={batch}: max|diff|={d:.6}  nd[0..3]={:?} wg[0..3]={:?}", &nd[..3], &wg[..3]);
}

fn main() {
    cmp(1);
    cmp(4);
    cmp(361); // window-attention batch
    cmp(1444); // 361 windows × 4 heads
}
