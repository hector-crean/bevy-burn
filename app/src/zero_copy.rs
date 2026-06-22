//! Experiment: how close can we get to *zero-copy* Bevy↔Burn texture interop?
//!
//! See `docs/DEVICE_INTEROP.md` for the full write-up of the three approaches.
//! This module proves the linchpin of the "GPU-copy" path: that from ordinary
//! app code we can reach the raw `wgpu::Buffer` backing a Burn tensor allocated
//! on the device shared with Bevy — and that this buffer carries `COPY_DST`, so
//! a GPU-side `copy_texture_to_buffer` could write Bevy's render target straight
//! into it with no CPU round-trip.

use bevy::prelude::*;
use burn::tensor::Tensor;
use burn_wgpu::{CubeBackend, WgpuRuntime};

use crate::BurnDevice;

/// The **un-fused** wgpu backend. `burn_wgpu::Wgpu` (with the `fusion` feature we
/// enable) is `Fusion<CubeBackend<..>>`, whose tensors are lazy `FusionTensor`s
/// with no concrete GPU handle. To reach the backing `wgpu::Buffer` we must use
/// the underlying `CubeBackend` directly. It resolves to the *same* shared device
/// (the client is keyed by `WgpuDevice`), so allocations land in the same pool.
type WgpuRaw = CubeBackend<WgpuRuntime, f32, i32, u32>;

/// One-shot proof, runs once after the shared Burn device is registered.
pub fn probe_zero_copy_experiment(
    burn_device: Option<Res<BurnDevice>>,
    mut done: Local<bool>,
) {
    if *done {
        return;
    }
    let Some(burn_device) = burn_device else {
        return;
    };
    *done = true;

    // Allocate a small tensor on the SHARED device (same wgpu device Bevy uses).
    let tensor = Tensor::<WgpuRaw, 1>::zeros([16], &burn_device.device);

    // Reach through Burn → CubeCL to the backing wgpu::Buffer.
    let cube = tensor.into_primitive().tensor(); // CubeTensor<WgpuRuntime>
    let resource = cube
        .client
        .get_resource(cube.handle.clone())
        .expect("get_resource for shared-device tensor");
    let wgpu_res = resource.resource(); // &WgpuResource { buffer, offset, size }
    let buffer = &wgpu_res.buffer; // &wgpu::Buffer (wgpu 29, same as Bevy)

    let usage = buffer.usage();
    let copy_dst = usage.contains(bevy::render::render_resource::BufferUsages::COPY_DST);
    info!(
        "🧪 zero-copy probe: reached Burn tensor's wgpu::Buffer on shared device — buffer={} bytes, usage={:?}, COPY_DST={}",
        buffer.size(),
        usage,
        copy_dst,
    );
    // CubeCL sub-allocates from large memory pages, so the tensor is a SLICE of a
    // bigger buffer. A copy_texture_to_buffer must target this offset/size, not 0.
    info!(
        "    tensor occupies offset={} size={} within that buffer — a GPU copy must write at this offset (no CPU round-trip).",
        wgpu_res.offset, wgpu_res.size,
    );
}
