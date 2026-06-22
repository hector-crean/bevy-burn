//! A real (tiny) Burn neural network that runs on the rendered frame.
//!
//! `EdgeDetector` is a genuine `conv2d` model — two 3×3 filters (Sobel X and Y)
//! over a grayscale image — executed on the GPU through Burn, on the **device
//! shared with Bevy** (see `device_sharing.rs`). It is deterministic and
//! interpretable: the output is the mean gradient magnitude of the frame, i.e.
//! "how much edge/detail is in view".
//!
//! This replaces the earlier placeholder that just multiplied tensors by
//! constants. The weights are fixed (not trained), but the forward pass is a
//! real convolution through `burn::nn::conv::Conv2d`.

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::PaddingConfig2d;
use burn::tensor::backend::Backend;
use burn::tensor::{ElementConversion, Tensor, TensorData};
use burn_wgpu::{Wgpu, WgpuDevice};

/// A fixed-weight edge-detection CNN: 1 input channel (grayscale) → 2 output
/// channels (horizontal/vertical gradient) via 3×3 convolutions.
#[derive(Module, Debug)]
pub struct EdgeDetector<B: Backend> {
    conv: Conv2d<B>,
}

impl<B: Backend> EdgeDetector<B> {
    /// Build the model and load Sobel kernels into the conv weights.
    pub fn new(device: &B::Device) -> Self {
        // [in=1, out=2], 3×3 kernels, no bias, padding keeps spatial size.
        let mut conv = Conv2dConfig::new([1, 2], [3, 3])
            .with_bias(false)
            .with_padding(PaddingConfig2d::Same)
            .init(device);

        // Conv weight shape is [out=2, in=1, kH=3, kW=3]. Overwrite the random
        // init with the two Sobel operators.
        #[rustfmt::skip]
        let sobel: [f32; 18] = [
            // channel 0 — Sobel X (vertical edges)
            -1.0, 0.0, 1.0,
            -2.0, 0.0, 2.0,
            -1.0, 0.0, 1.0,
            // channel 1 — Sobel Y (horizontal edges)
            -1.0, -2.0, -1.0,
             0.0,  0.0,  0.0,
             1.0,  2.0,  1.0,
        ];
        let weight =
            Tensor::<B, 4>::from_data(TensorData::new(sobel.to_vec(), [2, 1, 3, 3]), device);
        conv.weight = Param::from_tensor(weight);

        Self { conv }
    }

    /// Forward pass. Input: grayscale `[1, 1, H, W]` in `[0, 1]`.
    /// Returns the mean gradient magnitude (a single scalar "edge intensity").
    pub fn edge_intensity(&self, gray: Tensor<B, 4>) -> f32 {
        let grad = self.conv.forward(gray); // [1, 2, H, W] = (gx, gy)
        let magnitude = grad
            .powf_scalar(2.0) // gx², gy²
            .sum_dim(1) // [1, 1, H, W] = gx² + gy²
            .sqrt(); // sqrt → gradient magnitude
        magnitude.mean().into_scalar().elem::<f32>()
    }
}

/// Concrete alias used by the app.
pub type WgpuEdgeDetector = EdgeDetector<Wgpu>;

/// Build a grayscale `[1, 1, H, W]` tensor (Rec. 601 luminance) from raw RGBA8
/// bytes, uploaded to the shared GPU device.
pub fn rgba_to_gray_tensor(
    data: &[u8],
    width: usize,
    height: usize,
    device: &WgpuDevice,
) -> Tensor<Wgpu, 4> {
    let mut gray = vec![0.0f32; width * height];
    for i in 0..(width * height) {
        let r = data[i * 4] as f32 / 255.0;
        let g = data[i * 4 + 1] as f32 / 255.0;
        let b = data[i * 4 + 2] as f32 / 255.0;
        gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    }
    Tensor::<Wgpu, 1>::from_floats(gray.as_slice(), device).reshape([1, 1, height, width])
}
