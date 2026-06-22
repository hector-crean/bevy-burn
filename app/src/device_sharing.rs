//! Real device sharing between Bevy and Burn.
//!
//! Both Bevy (`bevy_render`) and Burn (`burn-wgpu` → `cubecl-wgpu`) resolve to the
//! **same** `wgpu` crate instance (29.x) in this workspace, so a `wgpu::Device`
//! created by Bevy is the *exact same Rust type* Burn expects. That lets us hand
//! Bevy's already-initialized device/queue/adapter/instance straight to Burn via
//! `burn_wgpu::init_device`, instead of letting Burn spin up its own independent
//! device. The result: one GPU context, one VRAM pool, shared resources.
//!
//! ## Why a plugin + `finish`, and why the render sub-app
//!
//! Bevy mirrors `RenderDevice`, `RenderQueue`, `RenderAdapter` and
//! `RenderAdapterInfo` into the **main** world, but keeps `RenderInstance` only in
//! the **render** world (see `bevy_render`'s `RenderResources::unpack_into`).
//! `WgpuSetup` needs the instance, so we read everything from the render sub-app.
//! We do it in `Plugin::finish`, which runs after `RenderPlugin::finish` has
//! actually created the device.

use bevy::prelude::*;
use bevy::render::renderer::RenderInstance;
use bevy::render::renderer::{RenderAdapter, RenderAdapterInfo, RenderDevice, RenderQueue};
use bevy::render::RenderApp;
use burn_wgpu::{init_device, WgpuDevice, WgpuSetup};

/// Holds the Burn `WgpuDevice` that is backed by Bevy's wgpu device.
///
/// Tensors created with this device allocate in the same VRAM pool Bevy renders
/// into, so a render target can become a Burn tensor without a second GPU context.
#[derive(Resource, Clone)]
pub struct BurnDevice {
    pub device: WgpuDevice,
}

impl BurnDevice {
    pub fn new(device: WgpuDevice) -> Self {
        Self { device }
    }
}

/// Registers Bevy's wgpu device with Burn and inserts [`BurnDevice`] into the main world.
///
/// Add this **after** `DefaultPlugins` so its `finish` runs after the renderer is up.
pub struct BurnSharingPlugin;

impl Plugin for BurnSharingPlugin {
    fn build(&self, _app: &mut App) {
        // All the work happens in `finish`, once the render device exists.
    }

    fn finish(&self, app: &mut App) {
        // Pull Bevy's live wgpu handles out of the render sub-app and build a
        // `WgpuSetup`. Scoped in a block so the render-app borrow ends before we
        // mutate the main `app` again.
        let setup = {
            let Some(render_app) = app.get_sub_app(RenderApp) else {
                error!("BurnSharingPlugin: RenderApp not found — is RenderPlugin enabled? Skipping device sharing.");
                return;
            };
            let world = render_app.world();

            let (
                Some(render_device),
                Some(render_queue),
                Some(render_adapter),
                Some(render_instance),
                Some(adapter_info),
            ) = (
                world.get_resource::<RenderDevice>(),
                world.get_resource::<RenderQueue>(),
                world.get_resource::<RenderAdapter>(),
                world.get_resource::<RenderInstance>(),
                world.get_resource::<RenderAdapterInfo>(),
            )
            else {
                error!("BurnSharingPlugin: render resources not ready in finish(); skipping device sharing.");
                return;
            };

            // `WgpuWrapper<T>` derefs to `T`; every inner wgpu handle is `Clone`
            // (Arc-backed), and `Backend` is a `Copy` enum.
            WgpuSetup {
                instance: (**render_instance.0).clone(),
                adapter: (**render_adapter.0).clone(),
                device: render_device.wgpu_device().clone(),
                queue: (**render_queue.0).clone(),
                backend: adapter_info.0.backend,
            }
        };

        // Register the shared device with Burn/CubeCL. From here, this `WgpuDevice`
        // resolves to Bevy's device in CubeCL's global client registry.
        let burn_device = init_device(setup, Default::default());

        info!("🔥 Burn is now sharing Bevy's wgpu device (single VRAM pool).");
        app.insert_resource(BurnDevice::new(burn_device));
    }
}
