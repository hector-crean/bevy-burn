mod device_sharing;
mod neural_rendering;
mod probe_scene;
mod texture_inference;

use bevy::prelude::*;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::RenderPlugin;
use burn_wgpu::WgpuDevice;
use device_sharing::create_shared_burn_device;
use probe_scene::*;

// Resource to hold the Burn device that shares Bevy's WebGPU device
#[derive(Resource)]
pub struct BurnDevice {
    pub device: WgpuDevice,
}

impl BurnDevice {
    fn new(device: WgpuDevice) -> Self {
        Self { device }
    }
}

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .init_resource::<InferenceResults>()
        .add_systems(
            Startup,
            (
                setup_scene,
                initialize_burn_device,
                setup_inference_ui,
            )
                .chain(),
        )
        .add_systems(
            Update,
            (
                rotate_probe_camera,
                update_frustum_visualization,
                run_probe_inference,
                update_inference_ui,
            ),
        )
        .run();
}

// Initialize Burn device to share Bevy's WebGPU device
fn initialize_burn_device(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    info!("Initializing Burn with Bevy's WebGPU device...");

    // Create a Burn device that shares Bevy's WebGPU device
    // See device_sharing.rs for implementation details
    let burn_device = create_shared_burn_device(&render_device, &render_queue);

    commands.insert_resource(BurnDevice::new(burn_device));
    info!("🔥 Burn device initialized and sharing VRAM with Bevy!");
}
