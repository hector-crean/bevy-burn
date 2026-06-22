mod camera_control;
mod compute;
mod device_sharing;
mod gpu_copy;
mod hud;
mod neural_rendering;
mod probe_camera;
mod probe_input;
mod probe_scene;
mod readback;
mod sam;
mod texture_inference;
mod yolo;
mod zero_copy;

use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use camera_control::MainCameraControlPlugin;
use compute::OutlineComputePlugin;
use device_sharing::BurnSharingPlugin;
use gpu_copy::GpuCopyPlugin;
use hud::HudPlugin;
use probe_input::ProbeInputPlugin;
use probe_camera::{DefaultCameraSettings, ProbeCameraControllerPlugin};
use probe_scene::*;
use readback::ReadbackInferencePlugin;

// Re-export so `crate::BurnDevice` keeps resolving for other modules.
pub use device_sharing::BurnDevice;

fn main() {
    App::new()
        // Point Bevy's asset root at the workspace `assets/` dir (baked in at
        // compile time) so it resolves whether run via `cargo run` or the binary
        // directly — Bevy otherwise looks relative to the executable/crate dir.
        .add_plugins(DefaultPlugins.set(AssetPlugin {
            file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/../assets").to_string(),
            ..default()
        }))
        // Registers Bevy's wgpu device with Burn (runs in `finish`, after the renderer is up).
        .add_plugins(BurnSharingPlugin)
        // Ported bild_camera probe controller (drives the probe camera transform).
        .add_plugins(ProbeCameraControllerPlugin::<DefaultCameraSettings>::default())
        // Switch control between main/probe cameras (C); double-click screen to align.
        .add_plugins(MainCameraControlPlugin)
        // YOLOv11 detection on the probe frame (shared Wgpu); boxes drawn on the screen.
        .add_plugins(yolo::YoloPlugin)
        // Near-plane as an interactive input surface (left-click → UV/pixel points).
        .add_plugins(ProbeInputPlugin)
        // MobileSAM (pure Burn, shared Wgpu): near-plane points → mask overlay (S).
        .add_plugins(sam::SamPlugin)
        // On-screen controls/hints overlay reflecting live state.
        .add_plugins(HudPlugin)
        // Inference backends (swap at runtime with `M`): GPU-copy (primary,
        // no CPU round-trip) and readback (secondary, GPU→CPU→GPU).
        .add_plugins(GpuCopyPlugin)
        .add_plugins(ReadbackInferencePlugin)
        // Burn-independent lane: a hand-written WGSL compute shader does outline
        // detection on the probe frame, output sampled by a UI panel (O to toggle).
        .add_plugins(OutlineComputePlugin)
        .init_resource::<InferenceResults>()
        .init_resource::<InferenceMethod>()
        .add_systems(
            Startup,
            (setup_scene, setup_inference_ui, configure_frustum_gizmos),
        )
        .add_systems(
            Update,
            (
                draw_probe_frustum,
                update_probe_screen,
                update_inference_ui,
                toggle_inference_method,
                zero_copy::probe_zero_copy_experiment,
                screenshot_on_key,
            ),
        )
        .run();
}

/// Press `P` to save a full-resolution capture of the window's framebuffer to
/// `kyoso-screenshot-N.png` in the working directory (for the README). Captures
/// the exact rendered pixels — crisper than an OS window grab, no window chrome,
/// and reusable. The counter avoids overwriting earlier shots.
fn screenshot_on_key(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut counter: Local<u32>,
) {
    if keys.just_pressed(KeyCode::KeyP) {
        let path = format!("kyoso-screenshot-{}.png", *counter);
        *counter += 1;
        info!("📸 saving screenshot → {path}");
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(path));
    }
}
