//! 3D probe camera scene with Burn ML inference.
//!
//! This module creates:
//! - A 3D scene with colored objects
//! - A probe camera that renders to texture
//! - ML inference on the probe camera's view
//! - Frustum visualization showing the probe camera's view
//! - Results displayed on the frustum

use bevy::camera::RenderTarget;
use bevy::prelude::*;
use bevy::render::render_resource::{
    Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};
use bevy::camera::visibility::RenderLayers;

use crate::probe_camera::near_plane::ToNearPlane;
use crate::probe_camera::{ControllerGate, ProbeCameraController, ProjectionClipPlaneExt};

/// Render layer for the probe's "screen" quad + frustum gizmos. The probe camera
/// renders only layer 0, so it never sees its own screen (no feedback loop); the
/// main camera renders both layers.
const VIZ_LAYER: usize = 1;

// ============================================================================
// Components
// ============================================================================

/// Marks the main camera
#[derive(Component)]
pub struct MainCamera;

/// Marks the probe camera
#[derive(Component)]
pub struct ProbeCamera {
    /// Resolution of the probe render target
    pub resolution: UVec2,
}

/// The "screen": a quad textured with the probe's live render target, drawn at
/// the probe frustum's view plane (rerun-keyhole style).
#[derive(Component)]
pub struct ProbeScreen;

/// UI panel showing inference results
#[derive(Component)]
pub struct InferencePanel;

// ============================================================================
// Resources
// ============================================================================

/// Stores the probe camera's render target
#[derive(Resource)]
pub struct ProbeRenderTarget {
    pub image: Handle<Image>,
    pub resolution: UVec2,
}

/// Stores the latest inference results
#[derive(Resource, Default)]
pub struct InferenceResults {
    /// Average color detected
    pub avg_color: Color,
    /// Dominant hue (0-360)
    pub dominant_hue: f32,
    /// Color classification
    pub classification: String,
    /// Mean gradient magnitude from the Sobel CNN (real Burn conv2d on the frame)
    pub edge_intensity: f32,
    /// Whether we have valid results
    pub has_results: bool,
}

// ============================================================================
// Setup Systems
// ============================================================================

/// Setup the 3D scene
pub fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
) {
    // Main camera (player view) — renders the scene (layer 0) AND the probe
    // visualization (layer VIZ_LAYER: the screen quad + frustum gizmos).
    commands.spawn((
        MainCamera,
        Camera3d::default(),
        Transform::from_xyz(10.0, 8.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
        RenderLayers::from_layers(&[0, VIZ_LAYER]),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 10000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(5.0, 10.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // Ground plane
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(20.0, 20.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.3, 0.3, 0.35))),
        Transform::from_xyz(0.0, -1.0, 0.0),
    ));

    // Grid of colored cubes (for the probe to look at)
    create_colored_cube_grid(&mut commands, &mut meshes, &mut materials);

    // A photo billboard with real people, so YOLO has COCO-detectable content.
    // Placed behind the cubes (from the probe's initial view) and facing +X
    // toward the probe at (5, 2, 0). Unlit + double-sided so it reads clearly.
    let photo: Handle<Image> = asset_server.load("test_field.png");
    commands.spawn((
        Mesh3d(meshes.add(Rectangle::new(8.0, 4.5))), // 16:9, fills the probe's view at the focus
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color_texture: Some(photo),
            unlit: true,
            double_sided: true,
            cull_mode: None,
            ..default()
        })),
        // At the probe's focus (origin), facing +X toward the probe at (5, 2, 0).
        Transform::from_xyz(0.0, 2.0, 0.0)
            .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)),
    ));

    // Create probe camera render target. 640×640 = YOLO's native input (stride-32
    // divisible) so the GPU-resident path needs no resize; 640×4=2560 is 256-aligned
    // for readback/GPU-copy row pitch.
    let resolution = UVec2::new(640, 640);
    let mut image = Image {
        texture_descriptor: TextureDescriptor {
            label: Some("probe_render_target"),
            size: Extent3d {
                width: resolution.x,
                height: resolution.y,
                depth_or_array_layers: 1,
            },
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            mip_level_count: 1,
            sample_count: 1,
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC // needed so the GPU can copy the texture back for readback
                | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        },
        ..default()
    };
    image.resize(Extent3d {
        width: resolution.x,
        height: resolution.y,
        depth_or_array_layers: 1,
    });

    let image_handle = images.add(image);

    // Probe camera — renders the scene into `image_handle` instead of the window,
    // and is driven by the ported bild_camera `ProbeCameraController` (orbit with
    // mouse-drag, scroll to zoom, WASD to move the focus point).
    // Focus on the photo billboard (centered at (0, 2, 0)) so YOLO frames the people.
    let probe_focus = Vec3::new(0.0, 2.0, 0.0);
    let probe_transform = Transform::from_xyz(5.0, 2.0, 0.0).looking_at(probe_focus, Vec3::Y);
    commands.spawn((
        ProbeCamera { resolution },
        Camera3d::default(),
        Camera {
            order: -1, // Render before the main camera
            ..default()
        },
        // In Bevy 0.19 the render target is its own component, not a `Camera` field.
        RenderTarget::Image(image_handle.clone().into()),
        probe_transform,
        ProbeCameraController::from_transform(&probe_transform, probe_focus),
        ControllerGate::Active,
    ));

    // Inference on the probe texture is provided by a pluggable backend
    // (GPU-copy by default, readback as a secondary option) — see the
    // `gpu_copy` and `readback` modules. Both read `ProbeRenderTarget`.
    commands.insert_resource(ProbeRenderTarget {
        image: image_handle.clone(),
        resolution,
    });

    // Spawn the textured "screen" quad showing the probe's live view.
    spawn_probe_screen(&mut commands, &mut meshes, &mut materials, image_handle);

    info!("🎬 Scene setup complete with probe camera");
}

fn create_colored_cube_grid(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
) {
    let cube_mesh = meshes.add(Cuboid::new(0.8, 0.8, 0.8));

    // Create a colorful grid of cubes
    for x in -2..=2 {
        for y in 0..3 {
            for z in -2..=2 {
                let hue = ((x + 2) * 36 + (z + 2) * 72 + y * 144) as f32;
                let color = Color::hsl(hue % 360.0, 0.8, 0.5);

                commands.spawn((
                    Mesh3d(cube_mesh.clone()),
                    MeshMaterial3d(materials.add(color)),
                    // Offset well off the probe→billboard line so they don't occlude.
                Transform::from_xyz(x as f32 * 1.5, y as f32 * 1.5, z as f32 * 1.5 + 14.0),
                ));
            }
        }
    }
}

/// How far in front of the probe camera the textured "screen" is drawn (world units).
const SCREEN_DISTANCE: f32 = 3.0;
/// How far the drawn frustum extends from the probe camera (world units).
const FRUSTUM_FAR: f32 = 13.0;

/// Corners of the probe frustum cross-section at `dist` from the camera, ordered
/// BL, BR, TR, TL — rays from the apex through the near-plane corners scaled out.
fn frustum_corners_at(apex: Vec3, near_corners: [Vec3; 4], near_dist: f32, dist: f32) -> [Vec3; 4] {
    let scale = dist / near_dist;
    std::array::from_fn(|i| apex + (near_corners[i] - apex) * scale)
}

/// Spawn the "screen": a unit quad textured with the probe's render target, on
/// the viz render layer (so the probe camera doesn't render it). Positioned each
/// frame by [`update_probe_screen`].
fn spawn_probe_screen(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
    probe_image: Handle<Image>,
) {
    let mesh = meshes.add(Rectangle::new(1.0, 1.0));
    let material = materials.add(StandardMaterial {
        base_color_texture: Some(probe_image),
        unlit: true,            // show the texture as-is, no scene lighting
        cull_mode: None,        // visible from both sides
        ..default()
    });
    commands.spawn((
        ProbeScreen,
        Mesh3d(mesh),
        MeshMaterial3d(material),
        Transform::default(),
        RenderLayers::layer(VIZ_LAYER),
    ));
}

// ============================================================================
// Update Systems
// ============================================================================

/// Draw the probe camera's frustum as gizmos so its field of view is visible.
///
/// Built from the [`NearPlane`](crate::probe_camera::NearPlane) geometry: the
/// near rectangle, a far rectangle (rays from the camera scaled to `FRUSTUM_FAR`),
/// and the connecting edges. Drawn on the viz layer so it isn't fed back into the
/// probe's own render target.
pub fn draw_probe_frustum(
    mut gizmos: Gizmos,
    probe: Query<(&Camera, &GlobalTransform, &Projection), With<ProbeCamera>>,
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

    let apex = gt.translation();
    let near_corners = near.corners();
    let screen_corners = frustum_corners_at(apex, near_corners, near_dist, SCREEN_DISTANCE);
    let far_corners = frustum_corners_at(apex, near_corners, near_dist, FRUSTUM_FAR);

    let bright = Color::srgb(0.1, 0.9, 1.0); // cyan: lens → screen
    let faint = Color::srgba(0.1, 0.9, 1.0, 0.3); // cyan: screen → far (FOV continues)
    let frame = Color::srgb(1.0, 1.0, 1.0); // white: the "monitor" frame

    let close = |c: [Vec3; 4]| [c[0], c[1], c[2], c[3], c[0]];

    // Lens → screen: the visible frustum to the textured monitor.
    for i in 0..4 {
        gizmos.line(apex, screen_corners[i], bright);
    }
    gizmos.linestrip(close(screen_corners), frame); // monitor frame around the screen quad

    // Screen → far: faint extension showing the field of view continuing into the scene.
    for i in 0..4 {
        gizmos.line(screen_corners[i], far_corners[i], faint);
    }
    gizmos.linestrip(close(far_corners), faint);
}

/// Position the textured screen quad at the probe's view plane, sized to the FOV.
pub fn update_probe_screen(
    probe: Query<(&Camera, &GlobalTransform, &Projection), With<ProbeCamera>>,
    mut screen: Query<&mut Transform, (With<ProbeScreen>, Without<ProbeCamera>)>,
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
    let Ok(mut tf) = screen.single_mut() else {
        return;
    };

    // Size of the frustum cross-section at SCREEN_DISTANCE.
    let scale = SCREEN_DISTANCE / near_dist;
    let half = near.half_extents * scale;
    tf.translation = gt.translation() + near.normal * SCREEN_DISTANCE;
    tf.rotation = gt.rotation();
    tf.scale = Vec3::new(half.x * 2.0, half.y * 2.0, 1.0);
}

/// Configure the default gizmo group to render only on the viz layer, so the
/// frustum lines appear in the main view but not in the probe's render target.
pub fn configure_frustum_gizmos(mut config_store: ResMut<GizmoConfigStore>) {
    let (config, _) = config_store.config_mut::<DefaultGizmoConfigGroup>();
    config.render_layers = RenderLayers::layer(VIZ_LAYER);
}

/// Selects which inference backend drives [`InferenceResults`] (the UI).
///
/// Both backends read the same probe render target on the shared device; this
/// just picks which one's output is shown. Toggle at runtime with `M`.
#[derive(Resource, Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum InferenceMethod {
    /// `copy_texture_to_buffer` into a Burn buffer — no CPU round-trip (default).
    #[default]
    GpuCopy,
    /// Bevy `Readback` → CPU bytes → Burn tensor. Secondary / comparison path.
    Readback,
}

impl InferenceMethod {
    pub fn label(&self) -> &'static str {
        match self {
            InferenceMethod::GpuCopy => "GPU-copy",
            InferenceMethod::Readback => "readback",
        }
    }
}

/// Toggle the active inference backend with the `M` key.
pub fn toggle_inference_method(
    keys: Res<ButtonInput<KeyCode>>,
    mut method: ResMut<InferenceMethod>,
) {
    if keys.just_pressed(KeyCode::KeyM) {
        *method = match *method {
            InferenceMethod::GpuCopy => InferenceMethod::Readback,
            InferenceMethod::Readback => InferenceMethod::GpuCopy,
        };
        info!("🔀 inference method → {}", method.label());
    }
}

/// Setup UI showing inference results
pub fn setup_inference_ui(mut commands: Commands) {
    commands
        .spawn((
            InferencePanel,
            Node {
                position_type: PositionType::Absolute,
                right: Val::Px(20.0),
                top: Val::Px(20.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(16.0)),
                row_gap: Val::Px(12.0),
                min_width: Val::Px(250.0),
                border_radius: BorderRadius::all(Val::Px(8.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.1, 0.1, 0.15, 0.9)),
        ))
        .with_children(|parent| {
            parent.spawn((
                Text::new("🔥 Probe Inference"),
                TextFont {
                    font_size: FontSize::Px(20.0),
                    ..default()
                },
                TextColor(Color::srgb(1.0, 0.8, 0.3)),
            ));

            parent.spawn((
                Text::new("Dominant Hue: --"),
                TextFont {
                    font_size: FontSize::Px(14.0),
                    ..default()
                },
                TextColor(Color::WHITE),
            ));

            parent.spawn((
                Text::new("Classification: --"),
                TextFont {
                    font_size: FontSize::Px(14.0),
                    ..default()
                },
                TextColor(Color::WHITE),
            ));

            parent.spawn((
                Text::new("Edge intensity (CNN): --"),
                TextFont {
                    font_size: FontSize::Px(14.0),
                    ..default()
                },
                TextColor(Color::srgb(0.6, 1.0, 0.7)),
            ));

            // Color preview
            parent.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(40.0),
                    border_radius: BorderRadius::all(Val::Px(4.0)),
                    ..default()
                },
                BackgroundColor(Color::srgb(0.3, 0.3, 0.3)),
            ));
        });
}

/// Update the inference UI
pub fn update_inference_ui(
    results: Res<InferenceResults>,
    method: Res<InferenceMethod>,
    panel: Query<&Children, With<InferencePanel>>,
    mut texts: Query<&mut Text>,
    mut backgrounds: Query<&mut BackgroundColor>,
) {
    if !results.has_results {
        return;
    }

    let Ok(children) = panel.single() else {
        return;
    };

    // Update text elements (simplified - you'd want better targeting)
    for (i, child) in children.iter().enumerate() {
        if let Ok(mut text) = texts.get_mut(child) {
            match i {
                0 => {
                    *text = Text::new(format!("🔥 Probe Inference [{}]  (M)", method.label()))
                }
                1 => *text = Text::new(format!("Dominant Hue: {:.1}°", results.dominant_hue)),
                2 => *text = Text::new(format!("Classification: {}", results.classification)),
                3 => {
                    *text = Text::new(format!(
                        "Edge intensity (CNN): {:.4}",
                        results.edge_intensity
                    ))
                }
                _ => {}
            }
        }

        // Update color swatch (now the 5th child, index 4)
        if i == 4 {
            if let Ok(mut bg) = backgrounds.get_mut(child) {
                *bg = BackgroundColor(results.avg_color);
            }
        }
    }
}

// `rotate_probe_camera` was removed — the probe camera transform is now owned by
// the ported `ProbeCameraController` (orbit/pan/zoom), not a hard-coded animation.
