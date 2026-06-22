mod camera_control;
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
use camera_control::MainCameraControlPlugin;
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
            ),
        )
        .run();
}
