//! MobileSAM segmentation wired to the near plane.
//!
//! Press **`S`** with at least one point placed on the probe "screen"
//! (left-click, see `probe_input`): the probe frame is read back, MobileSAM runs
//! on the **shared Wgpu device** (pure Burn — no ort) using the points as
//! foreground prompts, and the resulting mask is drawn as a translucent red
//! overlay on a quad coincident with the screen. `X` (clears points) clears it.

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::RenderLayers;
use bevy::picking::Pickable;
use bevy::prelude::*;
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use burn_wgpu::Wgpu;
use mobilesam::{MobileSam, Point as SamPoint};

use crate::probe_camera::near_plane::ToNearPlane;
use crate::probe_camera::traits::ProjectionClipPlaneExt;
use crate::probe_input::ProbePoints;
use crate::probe_scene::{ProbeCamera, ProbeRenderTarget};
use crate::BurnDevice;

const SCREEN_DISTANCE: f32 = 3.0; // must match probe_scene.rs
const VIZ_LAYER: usize = 1; // probe visualization layer

pub struct SamPlugin;

impl Plugin for SamPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SamModel>()
            .init_resource::<SamPending>()
            .add_systems(
                Startup,
                setup_sam_overlay.after(crate::probe_scene::setup_scene),
            )
            .add_systems(Update, (trigger_sam, position_sam_overlay, clear_on_empty));
    }
}

/// The MobileSAM model, lazily loaded onto the shared device on first use.
#[derive(Resource, Default)]
struct SamModel(Option<MobileSam<Wgpu>>);

#[derive(Resource, Default)]
struct SamPending(bool);

/// Handle to the translucent mask overlay texture (probe-frame sized RGBA).
#[derive(Resource)]
struct SamMask {
    image: Handle<Image>,
}

#[derive(Component)]
struct SamOverlay;

/// Create the (transparent) mask texture and the overlay quad on the viz layer.
fn setup_sam_overlay(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    target: Res<ProbeRenderTarget>,
) {
    let res = target.resolution;
    let mut image = Image::new_fill(
        Extent3d {
            width: res.x,
            height: res.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0, 0, 0, 0], // fully transparent
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::all(), // MAIN (mutate) + RENDER (sample)
    );
    image.texture_descriptor.usage |= TextureUsages::TEXTURE_BINDING;
    let handle = images.add(image);

    let material = materials.add(StandardMaterial {
        base_color_texture: Some(handle.clone()),
        unlit: true,
        alpha_mode: AlphaMode::Blend,
        double_sided: true,
        cull_mode: None,
        ..default()
    });

    commands.spawn((
        SamOverlay,
        Mesh3d(meshes.add(Rectangle::new(1.0, 1.0))),
        MeshMaterial3d(material),
        Transform::default(),
        RenderLayers::layer(VIZ_LAYER),
        // The overlay sits in front of the screen — don't let it intercept clicks
        // meant for the screen's point-placement observer.
        Pickable::IGNORE,
    ));
    commands.insert_resource(SamMask { image: handle });
}

/// Keep the overlay quad coincident with the screen plane (just in front).
fn position_sam_overlay(
    probe: Query<(&Camera, &GlobalTransform, &Projection), With<ProbeCamera>>,
    mut overlay: Query<&mut Transform, (With<SamOverlay>, Without<ProbeCamera>)>,
) {
    let Ok((camera, gt, projection)) = probe.single() else {
        return;
    };
    let Ok(near) = camera.to_near_plane(gt, projection) else {
        return;
    };
    let Some(near_dist) = projection.near_distance() else {
        return;
    };
    let Ok(mut tf) = overlay.single_mut() else {
        return;
    };
    let scale = SCREEN_DISTANCE / near_dist;
    let half = near.half_extents * scale;
    // The screen quad is opaque and faces back toward the probe/viewer, so the
    // overlay must sit slightly TOWARD the probe (−normal) to render in front of
    // it rather than be occluded behind it.
    tf.translation = gt.translation() + near.normal * (SCREEN_DISTANCE - 0.05);
    tf.rotation = gt.rotation();
    tf.scale = Vec3::new(half.x * 2.0, half.y * 2.0, 1.0);
}

/// `S` → run MobileSAM on the current points (one-shot readback).
fn trigger_sam(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    points: Res<ProbePoints>,
    target: Option<Res<ProbeRenderTarget>>,
    mut pending: ResMut<SamPending>,
) {
    if !keys.just_pressed(KeyCode::KeyS) {
        return;
    }
    let Some(target) = target else {
        return;
    };
    if points.0.is_empty() {
        info!("🟣 SAM: place a point on the near plane (left-click) first");
        return;
    }
    if pending.0 {
        return;
    }
    pending.0 = true;
    commands
        .spawn(Readback::texture(target.image.clone()))
        .observe(on_sam_capture);
    info!("🟣 SAM: segmenting from {} point(s)...", points.0.len());
}

/// Readback observer: run MobileSAM on the shared device, write the mask texture.
fn on_sam_capture(
    event: On<ReadbackComplete>,
    mut commands: Commands,
    target: Res<ProbeRenderTarget>,
    burn_device: Option<Res<BurnDevice>>,
    points: Res<ProbePoints>,
    sam_mask: Res<SamMask>,
    mut model: ResMut<SamModel>,
    mut images: ResMut<Assets<Image>>,
    mut pending: ResMut<SamPending>,
) {
    commands.entity(event.entity).despawn();
    if !pending.0 {
        return;
    }
    pending.0 = false;

    let Some(burn_device) = burn_device else {
        return;
    };
    let res = target.resolution;
    let expected = (res.x * res.y * 4) as usize;
    let data: &[u8] = &event;
    if data.len() < expected {
        return;
    }

    let sam = model
        .0
        .get_or_insert_with(|| MobileSam::<Wgpu>::new(&burn_device.device));
    let prompts: Vec<SamPoint> = points
        .0
        .iter()
        .map(|p| SamPoint {
            x: p.pixel.x,
            y: p.pixel.y,
            positive: true,
        })
        .collect();

    let Some(mask) = sam.segment(&data[..expected], res.x, res.y, &prompts) else {
        return;
    };

    // NOTE — output round-trip: `segment` pulls the mask off the GPU
    // (`into_data()`), and below we re-upload it as an `Image` texture. For this
    // dense output that's a full GPU→CPU→GPU trip on the *result*, the mirror of
    // the input-side round-trip we eliminate in `gpu_copy.rs`. It can be made
    // GPU-resident: keep the mask as a Burn tensor on the shared device and either
    // (A) bind its `wgpu::Buffer` as a read-only storage buffer in a custom overlay
    // material (true zero-copy), or (B) `copy_buffer_to_texture` it into this
    // Image's GpuImage (one same-device copy, no CPU). See
    // `docs/GPU_COMPUTE_SHARING.md` § "The return trip".
    if let Some(mut img) = images.get_mut(&sam_mask.image) {
        let mut buf = vec![0u8; expected];
        for (i, &v) in mask.data.iter().enumerate() {
            if v > 0 {
                let o = i * 4;
                buf[o] = 235;
                buf[o + 1] = 40;
                buf[o + 2] = 40;
                buf[o + 3] = 150; // translucent red
            }
        }
        img.data = Some(buf);
    }
    info!(
        "🟣 SAM mask: iou {:.3}, {} fg px",
        mask.iou,
        mask.data.iter().filter(|&&v| v > 0).count()
    );
}

/// Clear the mask overlay when the input points are cleared (`X`).
fn clear_on_empty(
    points: Res<ProbePoints>,
    sam_mask: Option<Res<SamMask>>,
    mut images: ResMut<Assets<Image>>,
    mut had_points: Local<bool>,
) {
    let now = !points.0.is_empty();
    if *had_points && !now {
        if let Some(sam_mask) = sam_mask {
            if let Some(mut img) = images.get_mut(&sam_mask.image) {
                if let Some(d) = img.data.as_mut() {
                    d.fill(0);
                }
            }
        }
    }
    *had_points = now;
}
