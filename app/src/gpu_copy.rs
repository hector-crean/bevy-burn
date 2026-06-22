//! The GPU-copy interop path: probe render target → Burn tensor with **no CPU
//! round-trip** (the alternative to readback, see `docs/DEVICE_INTEROP.md`).
//!
//! Each frame, a render-world system records a GPU `copy_texture_to_buffer` from
//! the probe camera's render target straight into the `wgpu::Buffer` backing a
//! Burn tensor on the shared device. The model then runs on that tensor. The
//! pixels never leave the GPU — producer (Bevy) and consumer (Burn) are the same
//! wgpu device and queue, so submissions are ordered.
//!
//! Design notes (validated in `zero_copy.rs`):
//! - We use the **un-fused** `CubeBackend` so the tensor has a concrete handle.
//! - We keep the render target `Rgba8UnormSrgb` (no render-format risk) and copy
//!   into an **Int** tensor (one `i32` per pixel = packed RGBA8), then unpack to
//!   grayscale on the GPU with Burn bitwise ops. No conversion happens on CPU.
//! - The copy targets the tensor's slice within CubeCL's memory page via the
//!   handle's `offset`.

use bevy::prelude::*;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_asset::RenderAssets;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::texture::GpuImage;
use bevy::render::{Render, RenderApp, RenderSystems};
use burn::tensor::{Int, Tensor};
use burn_wgpu::{CubeBackend, WgpuRuntime};

use crate::neural_rendering::EdgeDetector;
use crate::probe_scene::{InferenceMethod, InferenceResults, ProbeRenderTarget};
use crate::BurnDevice;

/// Un-fused wgpu backend (see `zero_copy.rs` for why fusion is bypassed here).
/// Public so other modules (e.g. `yolo`) can consume the GPU-resident frame tensor.
pub type WgpuRaw = CubeBackend<WgpuRuntime, f32, i32, u32>;

/// Plugin wiring the GPU-copy path: main-world setup + inference, and a
/// render-world system that records the texture→buffer copy each frame.
pub struct GpuCopyPlugin;

impl Plugin for GpuCopyPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractResourcePlugin::<GpuCopyConfig>::default())
            .add_systems(Update, (setup_gpu_copy, run_gpu_copy_inference).chain());

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            // Cleanup runs after the render graph, so the probe texture is drawn.
            render_app.add_systems(Render, record_gpu_copy.in_set(RenderSystems::Cleanup));
        }
    }
}

/// Shared with the render world: what to copy and where.
#[derive(Resource, Clone, ExtractResource)]
struct GpuCopyConfig {
    image: Handle<Image>,
    /// The `wgpu::Buffer` backing the Burn tensor (unifies to wgpu 29.0.3).
    buffer: wgpu::Buffer,
    /// Byte offset of the tensor's slice within `buffer` (CubeCL sub-allocates).
    offset: u64,
    bytes_per_row: u32,
    width: u32,
    height: u32,
}

/// Main-world handle to the Burn tensor the copy writes into. The render-world
/// `record_gpu_copy` refreshes it every frame, so consumers can read the latest
/// probe frame on-GPU at any time (e.g. the GPU-resident YOLO path).
#[derive(Resource)]
pub struct GpuCopyTensor {
    /// `[H*W]` i32 — one packed RGBA8 texel per element.
    pub packed: Tensor<WgpuRaw, 1, Int>,
    pub width: usize,
    pub height: usize,
}

/// Allocate the Burn tensor, extract its `wgpu::Buffer`/offset, publish config.
fn setup_gpu_copy(
    mut commands: Commands,
    burn_device: Option<Res<BurnDevice>>,
    target: Option<Res<ProbeRenderTarget>>,
    mut done: Local<bool>,
) {
    if *done {
        return;
    }
    let (Some(burn_device), Some(target)) = (burn_device, target) else {
        return;
    };
    *done = true;

    let w = target.resolution.x as usize;
    let h = target.resolution.y as usize;

    // One i32 per pixel; the texture copy writes H*W*4 bytes into this buffer.
    let packed = Tensor::<WgpuRaw, 1, Int>::zeros([w * h], &burn_device.device);

    // Reach the backing wgpu::Buffer (Int primitive IS the CubeTensor for CubeBackend).
    let cube = packed.clone().into_primitive();
    let resource = cube
        .client
        .get_resource(cube.handle.clone())
        .expect("get_resource for GPU-copy tensor");
    let wr = resource.resource();

    commands.insert_resource(GpuCopyConfig {
        image: target.image.clone(),
        buffer: wr.buffer.clone(),
        offset: wr.offset,
        bytes_per_row: (w * 4) as u32, // RGBA8; 512*4=2048 is 256-aligned
        width: w as u32,
        height: h as u32,
    });
    commands.insert_resource(GpuCopyTensor {
        packed,
        width: w,
        height: h,
    });
    info!(
        "🧬 GPU-copy path initialized: probe texture → Burn int buffer (offset {} bytes)",
        wr.offset
    );
}

/// Render world: record `copy_texture_to_buffer` (texture → Burn buffer) on the
/// shared queue. No CPU round-trip.
fn record_gpu_copy(
    config: Option<Res<GpuCopyConfig>>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let Some(config) = config else {
        return;
    };
    let Some(gpu_image) = gpu_images.get(&config.image) else {
        return;
    };

    let mut encoder = render_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("probe_gpu_copy"),
    });
    encoder.copy_texture_to_buffer(
        gpu_image.texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &config.buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: config.offset,
                bytes_per_row: Some(config.bytes_per_row),
                rows_per_image: Some(config.height),
            },
        },
        wgpu::Extent3d {
            width: config.width,
            height: config.height,
            depth_or_array_layers: 1,
        },
    );
    render_queue.0.submit([encoder.finish()]);
}

/// Main world: unpack the GPU-copied texels to grayscale on the GPU and run the
/// Sobel CNN — the same model as the readback path, fed by the no-CPU-copy path.
fn run_gpu_copy_inference(
    method: Res<InferenceMethod>,
    gpu_copy: Option<Res<GpuCopyTensor>>,
    burn_device: Option<Res<BurnDevice>>,
    mut results: ResMut<InferenceResults>,
    mut model: Local<Option<EdgeDetector<WgpuRaw>>>,
    mut logged: Local<bool>,
) {
    if *method != InferenceMethod::GpuCopy {
        return; // readback backend is active
    }
    let (Some(gpu_copy), Some(burn_device)) = (gpu_copy, burn_device) else {
        return;
    };
    let model = model.get_or_insert_with(|| EdgeDetector::new(&burn_device.device));

    let (w, h) = (gpu_copy.width, gpu_copy.height);
    let packed = &gpu_copy.packed;

    // Unpack little-endian RGBA8: R = bits 0-7, G = 8-15, B = 16-23. Masking with
    // 0xFF after each shift makes arithmetic vs logical shift irrelevant. Stays on GPU.
    let r = packed.clone().bitwise_and_scalar(0xFF).float();
    let g = packed
        .clone()
        .bitwise_right_shift_scalar(8)
        .bitwise_and_scalar(0xFF)
        .float();
    let b = packed
        .clone()
        .bitwise_right_shift_scalar(16)
        .bitwise_and_scalar(0xFF)
        .float();

    // Mean per-channel color in [0,1] (for the hue/classification UI).
    let mean_r: f32 = r.clone().mean().into_scalar() / 255.0;
    let mean_g: f32 = g.clone().mean().into_scalar() / 255.0;
    let mean_b: f32 = b.clone().mean().into_scalar() / 255.0;

    // Rec. 601 luminance → [1,1,H,W] → Sobel CNN edge intensity.
    let gray = r
        .mul_scalar(0.299 / 255.0)
        .add(g.mul_scalar(0.587 / 255.0))
        .add(b.mul_scalar(0.114 / 255.0));
    let edge = model.edge_intensity(gray.reshape([1, 1, h, w]));

    let hue = rgb_to_hue(mean_r, mean_g, mean_b);
    results.avg_color = Color::srgb(mean_r, mean_g, mean_b);
    results.dominant_hue = hue;
    results.classification = classify_hue(hue).to_string();
    results.edge_intensity = edge;
    results.has_results = true;

    // Confirm once that the copy delivered real (non-zero) frame data.
    if !*logged && edge > 0.0 {
        *logged = true;
        info!(
            "🧬 GPU-copy inference (no CPU round-trip): edge intensity {:.4}, hue {:.1}° → {}",
            edge, hue, results.classification
        );
    }
}

/// Hue (degrees) from sRGB components in `[0,1]`.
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

fn classify_hue(hue: f32) -> &'static str {
    match hue {
        h if h < 30.0 => "Red",
        h if h < 90.0 => "Yellow/Orange",
        h if h < 150.0 => "Green",
        h if h < 210.0 => "Cyan",
        h if h < 270.0 => "Blue",
        h if h < 330.0 => "Magenta/Purple",
        _ => "Red",
    }
}
