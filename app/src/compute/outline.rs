//! Burn-independent WGSL compute lane.
//!
//! A hand-written `outline.wgsl` compute shader runs Sobel edge / outline
//! detection on the probe camera's render target and writes the result into a
//! storage texture that the render pipeline samples directly (a picture-in-picture
//! UI panel). No Burn, no CubeCL, and no CPU round-trip — this is the *second* GPU
//! lane alongside the Burn/CubeCL inference path, and it closes the compute→render
//! "return trip" (a render pass sampling a texture a compute pass just wrote).
//!
//! The flow is the standard Bevy render-app compute shape — also the pattern used
//! in the physicsx simulators:
//! - `RenderStartup`               → build the bind group layout + queue the pipeline
//! - `Render / PrepareBindGroups`  → build the bind group from the GPU textures
//! - `RenderGraph` (before camera) → encode the compute pass + dispatch

use std::borrow::Cow;

use bevy::core_pipeline::schedule::camera_driver;
use bevy::prelude::*;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::binding_types::{texture_2d, texture_storage_2d, uniform_buffer};
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor, Extent3d,
    PipelineCache, ShaderStages, ShaderType, StorageTextureAccess, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, UniformBuffer,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderGraph, RenderQueue};
use bevy::render::texture::GpuImage;
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};

use crate::probe_scene::ProbeRenderTarget;

const SHADER_PATH: &str = "shaders/outline.wgsl";
const WORKGROUP_SIZE: u32 = 8;
/// Sobel-magnitude threshold for "this texel is an edge". Tuned for the probe scene.
const EDGE_THRESHOLD: f32 = 0.15;

/// Plugin: the WGSL compute outline lane + the UI panel that shows its output.
pub struct OutlineComputePlugin;

impl Plugin for OutlineComputePlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractResourcePlugin::<OutlineConfig>::default())
            .add_systems(Update, (setup_outline, toggle_outline));

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_systems(RenderStartup, init_outline_pipeline)
                .add_systems(
                    Render,
                    prepare_outline_bind_group.in_set(RenderSystems::PrepareBindGroups),
                )
                .add_systems(RenderGraph, record_outline.before(camera_driver));
        }
    }
}

/// Shared with the render world (extracted each frame): what to read/write and
/// the kernel params, plus the on/off toggle.
#[derive(Resource, Clone, ExtractResource)]
struct OutlineConfig {
    /// The probe render target (compute reads it as a sampled texture).
    src: Handle<Image>,
    /// The storage texture compute writes and the UI samples.
    dst: Handle<Image>,
    width: u32,
    height: u32,
    threshold: f32,
    enabled: bool,
}

/// Marks the picture-in-picture UI panel displaying the compute output.
#[derive(Component)]
struct OutlinePanel;

/// Kernel params, matching `OutlineParams` in `outline.wgsl` (std140 uniform).
#[derive(Clone, Copy, ShaderType)]
struct OutlineParams {
    width: u32,
    height: u32,
    threshold: f32,
    _pad: f32,
}

/// One-time main-world setup: allocate the storage output image, publish the
/// config, and spawn the UI panel that samples it. Waits for the probe target.
fn setup_outline(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    target: Option<Res<ProbeRenderTarget>>,
    mut done: Local<bool>,
) {
    if *done {
        return;
    }
    let Some(target) = target else {
        return;
    };
    *done = true;

    let (w, h) = (target.resolution.x, target.resolution.y);
    let size = Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };

    // Storage-writable output the compute shader writes and the UI samples.
    // Rgba8Unorm (linear) because storage textures cannot be sRGB.
    let mut image = Image {
        texture_descriptor: TextureDescriptor {
            label: Some("outline_compute_target"),
            size,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            mip_level_count: 1,
            sample_count: 1,
            usage: TextureUsages::STORAGE_BINDING
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST,
            view_formats: &[],
        },
        ..default()
    };
    image.resize(size);
    let dst = images.add(image);

    commands.insert_resource(OutlineConfig {
        src: target.image.clone(),
        dst: dst.clone(),
        width: w,
        height: h,
        threshold: EDGE_THRESHOLD,
        enabled: true,
    });

    // Picture-in-picture panel, bottom-right, showing the WGSL compute output —
    // the "return trip": a render pass (UI) sampling a texture a compute pass
    // wrote this frame, with no CPU readback.
    commands.spawn((
        OutlinePanel,
        ImageNode::new(dst),
        Node {
            position_type: PositionType::Absolute,
            right: Val::Px(20.0),
            bottom: Val::Px(20.0),
            width: Val::Px(200.0),
            height: Val::Px(200.0),
            ..default()
        },
        Visibility::Visible,
    ));

    info!("🟢 WGSL outline compute lane initialized (Burn-independent)");
}

/// Toggle the lane (and its panel) with the `O` key.
fn toggle_outline(
    keys: Res<ButtonInput<KeyCode>>,
    config: Option<ResMut<OutlineConfig>>,
    mut panel: Query<&mut Visibility, With<OutlinePanel>>,
) {
    if !keys.just_pressed(KeyCode::KeyO) {
        return;
    }
    let Some(mut config) = config else {
        return;
    };
    config.enabled = !config.enabled;
    let vis = if config.enabled {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for mut v in &mut panel {
        *v = vis;
    }
    info!(
        "🟢 WGSL outline lane: {}",
        if config.enabled { "on" } else { "off" }
    );
}

// ============================================================================
// Render world
// ============================================================================

/// Device-global pipeline objects (shared across views).
#[derive(Resource)]
struct OutlinePipeline {
    layout: BindGroupLayoutDescriptor,
    id: CachedComputePipelineId,
}

/// `RenderStartup`: build the bind group layout and queue the compute pipeline.
fn init_outline_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "outline_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                // src: sampled probe frame (TEXTURE_BINDING).
                texture_2d(TextureSampleType::Float { filterable: true }),
                // dst: storage output.
                texture_storage_2d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                // params.
                uniform_buffer::<OutlineParams>(false),
            ),
        ),
    );

    let id = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("outline_compute".into()),
        layout: vec![layout.clone()],
        shader: asset_server.load(SHADER_PATH),
        entry_point: Some(Cow::from("outline_main")),
        ..default()
    });

    commands.insert_resource(OutlinePipeline { layout, id });
}

/// The bind group built each frame from the current GPU textures.
#[derive(Resource)]
struct OutlineBindGroup(BindGroup);

/// `PrepareBindGroups`: write the uniform and build the bind group (src view +
/// dst storage view + params). Skips while disabled or before textures exist.
fn prepare_outline_bind_group(
    mut commands: Commands,
    config: Option<Res<OutlineConfig>>,
    pipeline: Option<Res<OutlinePipeline>>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let (Some(config), Some(pipeline)) = (config, pipeline) else {
        return;
    };
    if !config.enabled {
        return;
    }
    let (Some(src), Some(dst)) = (gpu_images.get(&config.src), gpu_images.get(&config.dst)) else {
        return;
    };

    let mut params = UniformBuffer::from(OutlineParams {
        width: config.width,
        height: config.height,
        threshold: config.threshold,
        _pad: 0.0,
    });
    params.write_buffer(&render_device, &render_queue);

    let layout = pipeline_cache.get_bind_group_layout(&pipeline.layout);
    let bind_group = render_device.create_bind_group(
        Some("outline_bind_group"),
        &layout,
        &BindGroupEntries::sequential((&src.texture_view, &dst.texture_view, &params)),
    );
    commands.insert_resource(OutlineBindGroup(bind_group));
}

/// `RenderGraph` (before `camera_driver`): encode the compute pass and dispatch.
/// Runs before any camera renders, so it reads last frame's probe content and the
/// UI samples this frame's fresh output — all GPU-resident.
fn record_outline(
    mut ctx: RenderContext,
    config: Option<Res<OutlineConfig>>,
    pipeline: Option<Res<OutlinePipeline>>,
    bind_group: Option<Res<OutlineBindGroup>>,
    pipeline_cache: Res<PipelineCache>,
) {
    let (Some(config), Some(pipeline), Some(bind_group)) = (config, pipeline, bind_group) else {
        return;
    };
    if !config.enabled {
        return;
    }
    let Some(compute_pipeline) = pipeline_cache.get_compute_pipeline(pipeline.id) else {
        return;
    };

    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("outline_pass"),
            ..default()
        });
    pass.set_pipeline(compute_pipeline);
    pass.set_bind_group(0, &bind_group.0, &[]);
    pass.dispatch_workgroups(
        config.width.div_ceil(WORKGROUP_SIZE),
        config.height.div_ceil(WORKGROUP_SIZE),
        1,
    );
}
