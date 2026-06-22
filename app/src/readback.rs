//! Secondary inference backend: GPU **readback** (the GPU→CPU→GPU path).
//!
//! Kept as a selectable alternative to the primary `gpu_copy` path for
//! comparison and as a simpler fallback (see `docs/DEVICE_INTEROP.md`). It is
//! only active when [`InferenceMethod::Readback`] is selected (toggle with `M`):
//! the `Readback` entity is spawned only then, so it costs nothing otherwise.

use bevy::prelude::*;
use bevy::render::gpu_readback::{Readback, ReadbackComplete};

use crate::neural_rendering::{rgba_to_gray_tensor, WgpuEdgeDetector};
use crate::probe_scene::{InferenceMethod, InferenceResults, ProbeRenderTarget};
use crate::texture_inference::{image_to_tensor, ColorAnalyzer};
use crate::BurnDevice;

/// Registers the readback backend (spawns/despawns its reader on demand).
pub struct ReadbackInferencePlugin;

impl Plugin for ReadbackInferencePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, sync_readback_entity);
    }
}

/// Marks the entity carrying the `Readback` component for the probe texture.
#[derive(Component)]
struct ProbeReadback;

/// Spawn the readback reader iff the method is `Readback`; despawn otherwise.
fn sync_readback_entity(
    mut commands: Commands,
    method: Res<InferenceMethod>,
    target: Option<Res<ProbeRenderTarget>>,
    existing: Query<Entity, With<ProbeReadback>>,
) {
    let want = *method == InferenceMethod::Readback;
    let has = !existing.is_empty();

    if want && !has {
        if let Some(target) = target {
            commands
                .spawn((ProbeReadback, Readback::texture(target.image.clone())))
                .observe(on_probe_readback);
        }
    } else if !want && has {
        for entity in &existing {
            commands.entity(entity).despawn();
        }
    }
}

/// Observer: turns the read-back RGBA8 bytes into a Burn tensor on the shared
/// device and runs the same Sobel CNN + color stats as the GPU-copy path.
fn on_probe_readback(
    event: On<ReadbackComplete>,
    burn_device: Option<Res<BurnDevice>>,
    target: Res<ProbeRenderTarget>,
    mut results: ResMut<InferenceResults>,
    mut model: Local<Option<WgpuEdgeDetector>>,
    mut logged: Local<bool>,
) {
    let Some(burn_device) = burn_device else {
        return;
    };

    let res = target.resolution;
    let (w, h) = (res.x as usize, res.y as usize);
    let expected = w * h * 4; // RGBA8

    // For a 512-wide RGBA8 texture each row is 2048 bytes (256-aligned) → no padding.
    let data: &[u8] = &event;
    if data.len() < expected {
        warn!("probe readback too small: {} < {}", data.len(), expected);
        return;
    }
    let pixels = &data[..expected];

    let model = model.get_or_insert_with(|| WgpuEdgeDetector::new(&burn_device.device));
    let gray = rgba_to_gray_tensor(pixels, w, h, &burn_device.device);
    let edge_intensity = model.edge_intensity(gray);

    let tensor = image_to_tensor(pixels, w, h, &burn_device.device);
    let analysis = ColorAnalyzer::new(burn_device.device.clone()).analyze(tensor);

    results.avg_color = analysis.to_color();
    results.dominant_hue = analysis.dominant_hue;
    results.classification = analysis.classify().to_string();
    results.edge_intensity = edge_intensity;
    results.has_results = true;

    if !*logged {
        *logged = true;
        info!(
            "📥 readback inference (GPU→CPU→GPU): {} bytes → edge intensity {:.4}, hue {:.1}° → {}",
            expected, edge_intensity, analysis.dominant_hue, results.classification
        );
    }
}
