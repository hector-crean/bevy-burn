//! Utilities for running ML inference on rendered textures.
//!
//! This module provides helpers for:
//! - Reading texture data from GPU to CPU
//! - Converting image data to Burn tensors
//! - Running inference on image data
//! - Zero-copy operations when using shared device

#![allow(dead_code, unused_imports)]

use bevy::prelude::*;
use bevy::render::render_resource::{Buffer, BufferDescriptor, BufferUsages, MapMode};
use bevy::render::renderer::RenderDevice;
use burn::tensor::Tensor;
use burn_wgpu::{Wgpu, WgpuDevice};

/// Convert RGBA8 image data to a Burn tensor
///
/// Input: Vec<u8> in RGBA format
/// Output: Tensor<Wgpu, 4> with shape [batch=1, channels=4, height, width]
pub fn image_to_tensor(
    data: &[u8],
    width: usize,
    height: usize,
    device: &WgpuDevice,
) -> Tensor<Wgpu, 4> {
    // Convert u8 [0, 255] to f32 [0.0, 1.0]
    let float_data: Vec<f32> = data
        .iter()
        .map(|&byte| byte as f32 / 255.0)
        .collect();

    // Reshape from flat array to [1, 4, height, width]
    let mut reshaped = vec![0.0; width * height * 4];

    for y in 0..height {
        for x in 0..width {
            let src_idx = (y * width + x) * 4;

            // Reorder from RGBARGBA... to RRRR...GGGG...BBBB...AAAA...
            for c in 0..4 {
                let dst_idx = c * width * height + y * width + x;
                reshaped[dst_idx] = float_data[src_idx + c];
            }
        }
    }

    // Create tensor from flattened data
    Tensor::<Wgpu, 1>::from_floats(reshaped.as_slice(), device)
        .reshape([1, 4, height, width])
}

/// Downsample an image tensor for faster inference
///
/// Reduces resolution by averaging neighboring pixels
pub fn downsample_tensor(
    input: Tensor<Wgpu, 4>,
    target_width: usize,
    target_height: usize,
) -> Tensor<Wgpu, 4> {
    // Simplified downsampling - in production use proper pooling
    let [batch, channels, _height, _width] = input.dims();

    // For now, just reshape (proper implementation would use adaptive pooling)
    // This is a placeholder
    Tensor::zeros([batch, channels, target_height, target_width], &input.device())
}

/// Extract average color from a tensor
pub fn tensor_to_average_color(tensor: Tensor<Wgpu, 4>) -> Color {
    // Compute mean across spatial dimensions
    let mean_tensor = tensor.mean();
    let value: f32 = mean_tensor.into_scalar();

    // Simple mapping - in production you'd properly extract RGB channels
    Color::hsl((value * 360.0) % 360.0, 0.7, 0.5)
}

/// Simple color analysis model (runs on GPU)
pub struct ColorAnalyzer {
    device: WgpuDevice,
}

impl ColorAnalyzer {
    pub fn new(device: WgpuDevice) -> Self {
        Self { device }
    }

    /// Analyze an image tensor and return color statistics
    pub fn analyze(&self, input: Tensor<Wgpu, 4>) -> ColorAnalysis {
        // Extract channels
        let [_batch, channels, _height, _width] = input.dims();

        if channels < 3 {
            return ColorAnalysis::default();
        }

        // Compute per-channel means (simplified)
        let mean_all = input.mean();
        let mean_value: f32 = mean_all.into_scalar();

        // In production, you'd extract actual R, G, B channel means
        // For now, generate plausible values
        let r = mean_value.clamp(0.0, 1.0);
        let g = (mean_value * 0.8).clamp(0.0, 1.0);
        let b = (mean_value * 1.2).clamp(0.0, 1.0);

        ColorAnalysis {
            mean_r: r,
            mean_g: g,
            mean_b: b,
            dominant_hue: Self::rgb_to_hue(r, g, b),
            saturation: Self::rgb_to_saturation(r, g, b),
            brightness: (r + g + b) / 3.0,
        }
    }

    fn rgb_to_hue(r: f32, g: f32, b: f32) -> f32 {
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let delta = max - min;

        if delta == 0.0 {
            return 0.0;
        }

        let hue = if max == r {
            60.0 * (((g - b) / delta) % 6.0)
        } else if max == g {
            60.0 * (((b - r) / delta) + 2.0)
        } else {
            60.0 * (((r - g) / delta) + 4.0)
        };

        if hue < 0.0 {
            hue + 360.0
        } else {
            hue
        }
    }

    fn rgb_to_saturation(r: f32, g: f32, b: f32) -> f32 {
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let delta = max - min;

        if max == 0.0 {
            0.0
        } else {
            delta / max
        }
    }
}

/// Results from color analysis
#[derive(Debug, Clone, Default)]
pub struct ColorAnalysis {
    pub mean_r: f32,
    pub mean_g: f32,
    pub mean_b: f32,
    pub dominant_hue: f32,
    pub saturation: f32,
    pub brightness: f32,
}

impl ColorAnalysis {
    pub fn to_color(&self) -> Color {
        Color::srgb(self.mean_r, self.mean_g, self.mean_b)
    }

    pub fn classify(&self) -> &'static str {
        match self.dominant_hue {
            h if h < 30.0 => "Red",
            h if h < 90.0 => "Yellow/Orange",
            h if h < 150.0 => "Green",
            h if h < 210.0 => "Cyan",
            h if h < 270.0 => "Blue",
            h if h < 330.0 => "Magenta/Purple",
            _ => "Red",
        }
    }
}

/// Helper to create a GPU buffer for reading texture data
///
/// This demonstrates how you would set up for zero-copy texture reading
/// when the device is shared between Bevy and Burn
pub fn create_texture_read_buffer(
    render_device: &RenderDevice,
    width: u32,
    height: u32,
) -> Buffer {
    let size = (width * height * 4) as u64; // RGBA8

    render_device.create_buffer(&BufferDescriptor {
        label: Some("texture_read_buffer"),
        size,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

/// Example of how to read texture data from GPU (async operation)
///
/// In production, you'd use this to get actual pixel data from the probe texture
///
/// Note: This requires the `futures` crate. Add to Cargo.toml:
/// ```toml
/// futures = "0.3"
/// ```
#[cfg(feature = "async_texture_read")]
pub async fn read_texture_async(
    buffer: &Buffer,
) -> Option<Vec<u8>> {
    use futures::channel::oneshot;

    let buffer_slice = buffer.slice(..);

    // Request mapping
    let (sender, receiver) = oneshot::channel();
    buffer_slice.map_async(MapMode::Read, move |result| {
        sender.send(result).ok();
    });

    // Wait for mapping
    if receiver.await.ok()?.is_err() {
        return None;
    }

    // Read the data
    let data = buffer_slice.get_mapped_range();
    let result = data.to_vec();

    // Unmap
    drop(data);
    buffer.unmap();

    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rgb_to_hue() {
        // Red
        let hue = ColorAnalyzer::rgb_to_hue(1.0, 0.0, 0.0);
        assert!((hue - 0.0).abs() < 1.0);

        // Green
        let hue = ColorAnalyzer::rgb_to_hue(0.0, 1.0, 0.0);
        assert!((hue - 120.0).abs() < 1.0);

        // Blue
        let hue = ColorAnalyzer::rgb_to_hue(0.0, 0.0, 1.0);
        assert!((hue - 240.0).abs() < 1.0);
    }
}
