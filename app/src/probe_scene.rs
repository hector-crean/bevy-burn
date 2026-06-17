//! 3D probe camera scene with Burn ML inference.
//!
//! This module creates:
//! - A 3D scene with colored objects
//! - A probe camera that renders to texture
//! - ML inference on the probe camera's view
//! - Frustum visualization showing the probe camera's view
//! - Results displayed on the frustum

use bevy::prelude::*;
use bevy::render::render_resource::{
    Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};
use burn::tensor::Tensor;
use burn_wgpu::Wgpu;

use crate::{texture_inference::ColorAnalyzer, BurnDevice};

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

/// The frustum visualization for the probe camera
#[derive(Component)]
pub struct ProbeFrustum;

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
) {
    // Main camera (player view)
    commands.spawn((
        MainCamera,
        Camera3d::default(),
        Transform::from_xyz(10.0, 8.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 10000.0,
            shadows_enabled: true,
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

    // Create probe camera render target
    let resolution = UVec2::new(512, 512);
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

    // Probe camera (looking at the scene from a different angle)
    commands.spawn((
        ProbeCamera { resolution },
        Camera3d::default(),
        Camera {
            order: -1, // Render before main camera
            // TODO: Set render target in Bevy 0.18
            // The API for render targets has changed
            ..default()
        },
        Transform::from_xyz(5.0, 2.0, 0.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // Store the render target
    commands.insert_resource(ProbeRenderTarget {
        image: image_handle,
        resolution,
    });

    // Spawn frustum visualization
    spawn_frustum_visualization(&mut commands, &mut meshes, &mut materials);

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
                    Transform::from_xyz(x as f32 * 1.5, y as f32 * 1.5, z as f32 * 1.5),
                ));
            }
        }
    }
}

fn spawn_frustum_visualization(
    commands: &mut Commands,
    meshes: &mut ResMut<Assets<Mesh>>,
    materials: &mut ResMut<Assets<StandardMaterial>>,
) {
    // Create a wireframe frustum mesh
    // This will be updated to match the probe camera's frustum
    let frustum_mesh = create_frustum_mesh();

    commands.spawn((
        ProbeFrustum,
        Mesh3d(meshes.add(frustum_mesh)),
        MeshMaterial3d(materials.add(Color::srgba(0.0, 1.0, 1.0, 0.3))),
        Transform::default(),
    ));
}

fn create_frustum_mesh() -> Mesh {
    // Create a pyramid mesh representing camera frustum
    // Near plane is smaller, far plane is larger
    let near_size = 0.5;
    let far_size = 2.0;
    let depth = 3.0;

    let _vertices: Vec<[f32; 3]> = vec![
        // Near plane (4 vertices)
        [-near_size, -near_size, 0.0],
        [near_size, -near_size, 0.0],
        [near_size, near_size, 0.0],
        [-near_size, near_size, 0.0],
        // Far plane (4 vertices)
        [-far_size, -far_size, depth],
        [far_size, -far_size, depth],
        [far_size, far_size, depth],
        [-far_size, far_size, depth],
    ];

    // Line list - each pair of indices represents a line
    let _indices: Vec<u32> = vec![
        // Near plane
        0, 1, 1, 2, 2, 3, 3, 0, // Far plane
        4, 5, 5, 6, 6, 7, 7, 4, // Connecting edges
        0, 4, 1, 5, 2, 6, 3, 7,
    ];

    // For now, return a simple cube mesh as placeholder
    // TODO: Implement proper line-list frustum when we understand Bevy 0.18 mesh API better
    Cuboid::new(1.0, 1.0, 1.0).mesh().build()
}

// ============================================================================
// Update Systems
// ============================================================================

/// Update frustum visualization to match probe camera
pub fn update_frustum_visualization(
    probe_camera: Query<&Transform, With<ProbeCamera>>,
    mut frustum: Query<&mut Transform, (With<ProbeFrustum>, Without<ProbeCamera>)>,
) {
    if let Ok(probe_transform) = probe_camera.single() {
        if let Ok(mut frustum_transform) = frustum.single_mut() {
            *frustum_transform = *probe_transform;
        }
    }
}

/// Run inference on the probe camera's view
pub fn run_probe_inference(
    burn_device: Option<Res<BurnDevice>>,
    mut results: ResMut<InferenceResults>,
) {
    let Some(burn_device) = burn_device else {
        return;
    };

    // Create analyzer using shared device
    let analyzer = ColorAnalyzer::new(burn_device.device.clone());

    // In a real implementation with actual GPU texture data:
    // 1. Copy probe render target to a read buffer
    // 2. Map buffer and read pixel data
    // 3. Convert to Burn tensor using image_to_tensor()
    // 4. Run analyzer.analyze() on the tensor

    // For now, create a synthetic tensor to demonstrate the pipeline
    let device = &burn_device.device;
    let batch_size = 1;
    let channels = 4;
    let height = 64; // Downsampled for faster inference
    let width = 64;

    // Create a gradient tensor as example data
    let mut data = vec![0.0f32; batch_size * channels * height * width];
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let hue = ((x + y) as f32 / (width + height) as f32) * 360.0;
            let (r, g, b) = hsl_to_rgb(hue, 0.7, 0.5);

            data[0 * height * width + idx] = r; // R channel
            data[1 * height * width + idx] = g; // G channel
            data[2 * height * width + idx] = b; // B channel
            data[3 * height * width + idx] = 1.0; // A channel
        }
    }

    let tensor = Tensor::<Wgpu, 1>::from_floats(data.as_slice(), device)
        .reshape([batch_size, channels, height, width]);

    // Run GPU-based analysis
    let analysis = analyzer.analyze(tensor);

    // Update results for UI
    results.avg_color = analysis.to_color();
    results.dominant_hue = analysis.dominant_hue;
    results.classification = analysis.classify().to_string();
    results.has_results = true;
}

// Helper to convert HSL to RGB
fn hsl_to_rgb(h: f32, s: f32, l: f32) -> (f32, f32, f32) {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = l - c / 2.0;

    let (r, g, b) = match h {
        h if h < 60.0 => (c, x, 0.0),
        h if h < 120.0 => (x, c, 0.0),
        h if h < 180.0 => (0.0, c, x),
        h if h < 240.0 => (0.0, x, c),
        h if h < 300.0 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };

    (r + m, g + m, b + m)
}

fn classify_hue(hue: f32) -> String {
    match hue {
        h if h < 30.0 => "Red",
        h if h < 90.0 => "Yellow",
        h if h < 150.0 => "Green",
        h if h < 210.0 => "Cyan",
        h if h < 270.0 => "Blue",
        h if h < 330.0 => "Magenta",
        _ => "Red",
    }
    .to_string()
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
                    font_size: 20.0,
                    ..default()
                },
                TextColor(Color::srgb(1.0, 0.8, 0.3)),
            ));

            parent.spawn((
                Text::new("Dominant Hue: --"),
                TextFont {
                    font_size: 14.0,
                    ..default()
                },
                TextColor(Color::WHITE),
            ));

            parent.spawn((
                Text::new("Classification: --"),
                TextFont {
                    font_size: 14.0,
                    ..default()
                },
                TextColor(Color::WHITE),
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
                1 => *text = Text::new(format!("Dominant Hue: {:.1}°", results.dominant_hue)),
                2 => *text = Text::new(format!("Classification: {}", results.classification)),
                _ => {}
            }
        }

        // Update color swatch
        if i == 3 {
            if let Ok(mut bg) = backgrounds.get_mut(child) {
                *bg = BackgroundColor(results.avg_color);
            }
        }
    }
}

/// Simple camera rotation for demo
pub fn rotate_probe_camera(time: Res<Time>, mut probe: Query<&mut Transform, With<ProbeCamera>>) {
    let Ok(mut transform) = probe.single_mut() else {
        return;
    };

    // Rotate around the origin
    let angle = time.elapsed_secs() * 0.3;
    let radius = 5.0;
    let height = 2.0;

    transform.translation = Vec3::new(
        angle.cos() * radius,
        height + (angle * 2.0).sin() * 0.5,
        angle.sin() * radius,
    );

    transform.look_at(Vec3::ZERO, Vec3::Y);
}
