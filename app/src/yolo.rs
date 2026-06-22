//! YOLOv11 object detection on the probe frame, on the **shared Wgpu device**,
//! with world-space labels and a sampling-mode state machine.
//!
//! ## Sampling modes ([`YoloSamplingMode`], a Bevy `States`; cycle with `V`)
//! - **OneShot** (default): detect on `Y` (and once at startup). When the probe
//!   moves afterward the snapshot is **stale** — boxes/labels grey out as a cue
//!   to re-press `Y`.
//! - **Continuous**: detect every ~0.1 s (always fresh; GPU-resident).
//! - **Off**: clears the overlay; no detection.
//!
//! ## Frame input path ([`YoloInput`]; toggle with `B`)
//! - **GpuResident** (default): read the shared-device `gpu_copy` tensor and run
//!   `forward` directly — no CPU round-trip. (Probe target is 640², YOLO-native.)
//! - **Readback**: Bevy readback → CPU → `yolov11::detect`.
//!
//! ## Overlay
//! Boxes are gizmo rectangles on the near-plane screen quad; labels are UI text
//! projected onto each box via the main camera (`world_to_viewport`), following
//! `bild_ui`'s worldspace-node pattern.

use bevy::prelude::*;
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use burn::tensor::Tensor;
use burn_remote::{RemoteBackend, RemoteDevice};
use burn_wgpu::Wgpu;
use crossbeam_channel::{unbounded, Receiver, Sender};
use image::{DynamicImage, RgbaImage};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;
use yolov11::model::yolov11n;
use yolov11::preprocessing::{preprocess_image_with_config, PreprocessConfig};
use yolov11::{detect, Detection, PostprocessConfig, PreprocessMeta, YoloConfig, YoloVariant};

use crate::gpu_copy::{GpuCopyTensor, WgpuRaw};
use crate::probe_camera::near_plane::{NearPlane, ToNearPlane};
use crate::probe_camera::traits::ProjectionClipPlaneExt;
use crate::probe_scene::{MainCamera, ProbeCamera, ProbeRenderTarget};
use crate::BurnDevice;

const SCREEN_DISTANCE: f32 = 3.0; // must match probe_scene.rs
const AUTO_SNAPSHOT_AFTER: f32 = 1.0;
const CONTINUOUS_INTERVAL: f32 = 0.1; // ~10 Hz
const CONFIDENCE: f32 = 0.25;

pub struct YoloPlugin;

impl Plugin for YoloPlugin {
    fn build(&self, app: &mut App) {
        app.init_state::<YoloSamplingMode>()
            .init_resource::<YoloDetections>()
            .init_resource::<YoloPending>()
            .init_resource::<YoloInput>()
            .init_resource::<YoloModel>()
            .init_resource::<YoloLabels>()
            .init_resource::<RemoteYolo>()
            .add_systems(OnEnter(YoloSamplingMode::Off), clear_detections)
            .add_systems(
                Update,
                (
                    cycle_mode,
                    toggle_input,
                    oneshot_snapshot.run_if(in_state(YoloSamplingMode::OneShot)),
                    detect_staleness.run_if(in_state(YoloSamplingMode::OneShot)),
                    continuous_sample.run_if(in_state(YoloSamplingMode::Continuous)),
                    trigger_remote_yolo,
                    poll_remote_yolo,
                    draw_yolo_overlay,
                ),
            )
            .add_systems(PostUpdate, sync_yolo_labels);
    }
}

// ---------------------------------------------------------------------------
// State + resources
// ---------------------------------------------------------------------------

/// How often YOLO samples the probe frame (cycle with `V`).
#[derive(States, Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum YoloSamplingMode {
    /// Detect on demand (`Y`); grey out when the view changes (stale).
    #[default]
    OneShot,
    /// Detect continuously (~10 Hz).
    Continuous,
    /// No detection; overlay cleared.
    Off,
}

impl YoloSamplingMode {
    fn next(self) -> Self {
        match self {
            YoloSamplingMode::OneShot => YoloSamplingMode::Continuous,
            YoloSamplingMode::Continuous => YoloSamplingMode::Off,
            YoloSamplingMode::Off => YoloSamplingMode::OneShot,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            YoloSamplingMode::OneShot => "one-shot",
            YoloSamplingMode::Continuous => "continuous",
            YoloSamplingMode::Off => "off",
        }
    }
}

/// Which frame-input path YOLO uses (toggle with `B`).
#[derive(Resource, Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum YoloInput {
    #[default]
    GpuResident,
    Readback,
}

impl YoloInput {
    pub fn label(self) -> &'static str {
        match self {
            YoloInput::GpuResident => "GPU-resident (no CPU)",
            YoloInput::Readback => "readback (CPU round-trip)",
        }
    }
}

/// Latest detections plus staleness tracking.
#[derive(Resource, Default)]
pub struct YoloDetections {
    pub boxes: Vec<Detection>,
    pub frame: (u32, u32),
    /// Probe pose (translation, rotation) when these detections were captured.
    snapshot_view: Option<(Vec3, Quat)>,
    /// True when the probe has moved since the snapshot (one-shot only).
    pub stale: bool,
    /// True when these came from the remote heavy model (yolo11x) — tints the
    /// overlay to distinguish it from the local yolo11n.
    pub remote: bool,
}

#[derive(Resource, Default)]
struct YoloPending(bool);

/// The model, loaded once on the un-fused backend, shared by both sampling modes.
#[derive(Resource, Default)]
struct YoloModel(Option<yolov11n::Model<WgpuRaw>>);

/// Pool of world-space label UI entities (one per detection).
#[derive(Resource, Default)]
struct YoloLabels(Vec<Entity>);

/// Marker for the label UI nodes.
#[derive(Component)]
struct YoloLabel;

// ---------------------------------------------------------------------------
// Input handling
// ---------------------------------------------------------------------------

fn cycle_mode(
    keys: Res<ButtonInput<KeyCode>>,
    current: Res<State<YoloSamplingMode>>,
    mut next: ResMut<NextState<YoloSamplingMode>>,
) {
    if keys.just_pressed(KeyCode::KeyV) {
        let n = current.get().next();
        next.set(n);
        info!("🟦 YOLO sampling → {}", n.label());
    }
}

fn toggle_input(keys: Res<ButtonInput<KeyCode>>, mut input: ResMut<YoloInput>) {
    if keys.just_pressed(KeyCode::KeyB) {
        *input = match *input {
            YoloInput::GpuResident => YoloInput::Readback,
            YoloInput::Readback => YoloInput::GpuResident,
        };
        info!("🟦 YOLO input → {}", input.label());
    }
}

fn clear_detections(mut detections: ResMut<YoloDetections>) {
    detections.boxes.clear();
    detections.snapshot_view = None;
    detections.stale = false;
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn oneshot_snapshot(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    input: Res<YoloInput>,
    target: Option<Res<ProbeRenderTarget>>,
    gpu_copy: Option<Res<GpuCopyTensor>>,
    burn_device: Option<Res<BurnDevice>>,
    probe: Query<&GlobalTransform, With<ProbeCamera>>,
    mut detections: ResMut<YoloDetections>,
    mut pending: ResMut<YoloPending>,
    mut model: ResMut<YoloModel>,
    time: Res<Time>,
    mut elapsed: Local<f32>,
    mut auto_done: Local<bool>,
) {
    let Some(target) = target else {
        return;
    };
    *elapsed += time.delta_secs();
    let auto = !*auto_done && *elapsed >= AUTO_SNAPSHOT_AFTER;
    let manual = keys.just_pressed(KeyCode::KeyY);
    if !(auto || manual) {
        return;
    }

    match *input {
        YoloInput::GpuResident => {
            let (Some(gpu_copy), Some(burn_device)) = (gpu_copy, burn_device) else {
                return;
            };
            *auto_done |= auto;
            let m = ensure_model(&mut model, &burn_device);
            let boxes = gpu_resident_snapshot(&gpu_copy, m);
            log_detections("one-shot/GPU", &boxes);
            store(&mut detections, boxes, (gpu_copy.width as u32, gpu_copy.height as u32), &probe);
        }
        YoloInput::Readback => {
            if pending.0 {
                return;
            }
            *auto_done |= auto;
            pending.0 = true;
            commands
                .spawn(Readback::texture(target.image.clone()))
                .observe(on_readback_captured);
            info!("🟦 YOLO snapshot requested (readback)");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn continuous_sample(
    gpu_copy: Option<Res<GpuCopyTensor>>,
    burn_device: Option<Res<BurnDevice>>,
    probe: Query<&GlobalTransform, With<ProbeCamera>>,
    mut detections: ResMut<YoloDetections>,
    mut model: ResMut<YoloModel>,
    time: Res<Time>,
    mut acc: Local<f32>,
) {
    let (Some(gpu_copy), Some(burn_device)) = (gpu_copy, burn_device) else {
        return;
    };
    *acc += time.delta_secs();
    if *acc < CONTINUOUS_INTERVAL {
        return;
    }
    *acc = 0.0;
    // Continuous always uses the cheap GPU-resident path (no per-frame readback).
    let m = ensure_model(&mut model, &burn_device);
    let boxes = gpu_resident_snapshot(&gpu_copy, m);
    store(&mut detections, boxes, (gpu_copy.width as u32, gpu_copy.height as u32), &probe);
}

/// Flag the one-shot snapshot stale once the probe has moved away from it.
fn detect_staleness(
    probe: Query<&GlobalTransform, With<ProbeCamera>>,
    mut detections: ResMut<YoloDetections>,
) {
    let Some((spos, srot)) = detections.snapshot_view else {
        return;
    };
    let Ok(gt) = probe.single() else {
        return;
    };
    let moved =
        gt.translation().distance(spos) > 0.02 || gt.rotation().angle_between(srot) > 0.01;
    if moved != detections.stale {
        detections.stale = moved;
    }
}

fn store(
    detections: &mut YoloDetections,
    boxes: Vec<Detection>,
    frame: (u32, u32),
    probe: &Query<&GlobalTransform, With<ProbeCamera>>,
) {
    detections.boxes = boxes;
    detections.frame = frame;
    detections.stale = false;
    detections.remote = false;
    detections.snapshot_view = probe.single().ok().map(|gt| (gt.translation(), gt.rotation()));
}

fn ensure_model<'a>(
    model: &'a mut YoloModel,
    burn_device: &BurnDevice,
) -> &'a yolov11n::Model<WgpuRaw> {
    model
        .0
        .get_or_insert_with(|| yolov11n::load_from_embedded_bytes::<WgpuRaw>(&burn_device.device))
}

/// GPU-resident inference: unpack the packed RGBA tensor to `[1,3,H,W]` on the
/// GPU and run YOLO's `forward` on the shared device. No CPU round-trip.
fn gpu_resident_snapshot(
    gpu_copy: &GpuCopyTensor,
    model: &yolov11n::Model<WgpuRaw>,
) -> Vec<Detection> {
    let (w, h) = (gpu_copy.width, gpu_copy.height);
    let packed = &gpu_copy.packed;
    let channel = |shift: i32| {
        packed
            .clone()
            .bitwise_right_shift_scalar(shift)
            .bitwise_and_scalar(0xFF)
            .float()
            .mul_scalar(1.0 / 255.0)
            .reshape([1, 1, h, w])
    };
    let input = Tensor::cat(vec![channel(0), channel(8), channel(16)], 1); // [1,3,H,W]
    let output = model.forward(input); // [1, 84, N]

    let meta = PreprocessMeta::resize(w as u32, h as u32, w as u32, h as u32);
    let mut config = PostprocessConfig::with_coco_classes();
    config.confidence_threshold = CONFIDENCE;
    yolov11::postprocessing::postprocess(output, &meta, &config).unwrap_or_else(|e| {
        warn!("YOLO postprocess failed: {e}");
        Vec::new()
    })
}

/// Readback observer (one-shot path): run YOLO via the stock CPU path, despawn.
fn on_readback_captured(
    event: On<ReadbackComplete>,
    mut commands: Commands,
    target: Res<ProbeRenderTarget>,
    burn_device: Option<Res<BurnDevice>>,
    probe: Query<&GlobalTransform, With<ProbeCamera>>,
    mut detections: ResMut<YoloDetections>,
    mut pending: ResMut<YoloPending>,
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
    let Some(img) = RgbaImage::from_raw(res.x, res.y, data[..expected].to_vec()) else {
        return;
    };
    let dynimg = DynamicImage::ImageRgba8(img);
    let config = YoloConfig::new(YoloVariant::V11Nano).with_confidence_threshold(CONFIDENCE);
    match detect::<Wgpu>(&dynimg, &config, &burn_device.device) {
        Ok(boxes) => {
            log_detections("one-shot/readback", &boxes);
            store(&mut detections, boxes, (res.x, res.y), &probe);
        }
        Err(e) => warn!("YOLO detect failed: {e}"),
    }
}

fn log_detections(path: &str, boxes: &[Detection]) {
    if boxes.is_empty() {
        return;
    }
    info!(
        "🟦 YOLO [{path}]: {} detection(s): {}",
        boxes.len(),
        boxes
            .iter()
            .map(|d| format!(
                "{}({:.0}%)",
                d.class_name.as_deref().unwrap_or("?"),
                d.confidence * 100.0
            ))
            .collect::<Vec<_>>()
            .join(", ")
    );
}

// ---------------------------------------------------------------------------
// Overlay (boxes + world-space labels)
// ---------------------------------------------------------------------------

/// Screen-plane basis for mapping frame-pixel coords → world points on the quad.
struct ScreenBasis {
    center: Vec3,
    right: Vec3,
    up: Vec3,
    half: Vec2,
    frame: Vec2,
}

impl ScreenBasis {
    fn build(
        camera: &Camera,
        gt: &GlobalTransform,
        projection: &Projection,
        near: &NearPlane,
        frame: (u32, u32),
    ) -> Option<Self> {
        let _ = camera;
        let near_dist = projection.near_distance()?;
        let scale = SCREEN_DISTANCE / near_dist;
        Some(ScreenBasis {
            center: gt.translation() + near.normal * SCREEN_DISTANCE,
            right: gt.right().as_vec3(),
            up: gt.up().as_vec3(),
            half: near.half_extents * scale,
            frame: Vec2::new(frame.0 as f32, frame.1 as f32),
        })
    }

    /// Frame pixel (x,y), image y-down → world point on the screen.
    fn to_world(&self, px: f32, py: f32) -> Vec3 {
        let u = px / self.frame.x;
        let v = py / self.frame.y;
        self.center + self.right * ((u - 0.5) * 2.0 * self.half.x)
            + self.up * ((0.5 - v) * 2.0 * self.half.y)
    }
}

fn draw_yolo_overlay(
    mut gizmos: Gizmos,
    detections: Res<YoloDetections>,
    probe: Query<(&Camera, &GlobalTransform, &Projection), With<ProbeCamera>>,
) {
    if detections.boxes.is_empty() {
        return;
    }
    let Ok((camera, gt, projection)) = probe.single() else {
        return;
    };
    let Ok(near) = camera.to_near_plane(gt, projection) else {
        return;
    };
    let Some(basis) = ScreenBasis::build(camera, gt, projection, &near, detections.frame) else {
        return;
    };

    // Grey out when stale; cyan for the remote heavy model, red for local nano.
    let color = if detections.stale {
        Color::srgba(0.5, 0.5, 0.5, 0.5)
    } else if detections.remote {
        Color::srgb(0.2, 0.9, 1.0)
    } else {
        Color::srgb(1.0, 0.25, 0.2)
    };
    for d in &detections.boxes {
        let b = &d.bbox;
        let c = [
            basis.to_world(b.x1, b.y1),
            basis.to_world(b.x2, b.y1),
            basis.to_world(b.x2, b.y2),
            basis.to_world(b.x1, b.y2),
        ];
        gizmos.linestrip([c[0], c[1], c[2], c[3], c[0]], color);
    }
}

/// Position UI text labels over each box, projected via the main camera
/// (`world_to_viewport`) — the `bild_ui` worldspace-node pattern, pooled.
#[allow(clippy::type_complexity)]
fn sync_yolo_labels(
    mut commands: Commands,
    detections: Res<YoloDetections>,
    mut labels: ResMut<YoloLabels>,
    main_cam: Query<(&Camera, &GlobalTransform), With<MainCamera>>,
    probe: Query<(&Camera, &GlobalTransform, &Projection), (With<ProbeCamera>, Without<MainCamera>)>,
    mut nodes: Query<(&mut Node, &mut Text, &mut TextColor, &mut Visibility), With<YoloLabel>>,
) {
    let n = detections.boxes.len();

    // Grow/shrink the pool to match detection count.
    while labels.0.len() < n {
        let e = commands
            .spawn((
                YoloLabel,
                Node {
                    position_type: PositionType::Absolute,
                    padding: UiRect::axes(Val::Px(4.0), Val::Px(1.0)),
                    ..default()
                },
                Text::new(""),
                TextFont {
                    font_size: FontSize::Px(12.0),
                    ..default()
                },
                TextColor(Color::WHITE),
                BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.6)),
            ))
            .id();
        labels.0.push(e);
    }
    while labels.0.len() > n {
        if let Some(e) = labels.0.pop() {
            commands.entity(e).despawn();
        }
    }
    if n == 0 {
        return;
    }

    let Ok((cam, cam_gt)) = main_cam.single() else {
        return;
    };
    let Ok((pcam, pgt, proj)) = probe.single() else {
        return;
    };
    let Ok(near) = pcam.to_near_plane(pgt, proj) else {
        return;
    };
    let Some(basis) = ScreenBasis::build(pcam, pgt, proj, &near, detections.frame) else {
        return;
    };

    let text_color = if detections.stale {
        Color::srgba(0.7, 0.7, 0.7, 0.6)
    } else {
        Color::WHITE
    };

    for (i, d) in detections.boxes.iter().enumerate() {
        let Some(&entity) = labels.0.get(i) else {
            continue;
        };
        let Ok((mut node, mut text, mut color, mut vis)) = nodes.get_mut(entity) else {
            continue;
        };
        // Anchor the label at the box's top-left, projected into the main window.
        let anchor = basis.to_world(d.bbox.x1, d.bbox.y1);
        match cam.world_to_viewport(cam_gt, anchor) {
            Ok(p) => {
                node.left = Val::Px(p.x);
                node.top = Val::Px(p.y - 16.0); // sit just above the box
                *vis = Visibility::Inherited;
                *text = Text::new(format!(
                    "{} {:.0}%",
                    d.class_name.as_deref().unwrap_or("?"),
                    d.confidence * 100.0
                ));
                *color = TextColor(text_color);
            }
            Err(_) => *vis = Visibility::Hidden,
        }
    }
}

// ---------------------------------------------------------------------------
// Remote heavy model (yolo11x via burn-remote) — press `R`
// ---------------------------------------------------------------------------
//
// The light yolo11n runs locally on the shared Wgpu device (above). The HEAVY
// yolo11x is routed to a separate compute server over websocket via
// burn-remote: `RemoteBackend` is a normal Burn backend whose ops serialize to
// the server. Start the server first:
//
//   cargo run -p remote --bin server --release -- 3000
//
// then press `R` in the app. Results flow into the same `YoloDetections`
// resource (rendered in cyan to distinguish from the local nano).
//
// Inference runs on a dedicated worker thread that loads yolo11x onto the remote
// device ONCE and processes frames from a channel — so weights upload once, not
// per request. Remote ops block, so they must never run on the Bevy main thread.

const REMOTE_DEFAULT_URL: &str = "ws://localhost:3000";

type FrameMsg = (Vec<u8>, u32, u32); // rgba bytes, width, height
type ResultMsg = (Vec<Detection>, u32, u32); // boxes, width, height

/// Channels to the remote-inference worker thread (spawned lazily once the
/// server is confirmed reachable).
#[derive(Resource)]
struct RemoteYolo {
    url: String,
    worker: Option<(Sender<FrameMsg>, Receiver<ResultMsg>)>,
    busy: bool,
}

impl Default for RemoteYolo {
    fn default() -> Self {
        let url = std::env::var("REMOTE_YOLO_URL").unwrap_or_else(|_| REMOTE_DEFAULT_URL.into());
        Self {
            url,
            worker: None,
            busy: false,
        }
    }
}

/// TCP pre-flight: is the websocket server reachable? Tries ALL resolved
/// addresses (e.g. `localhost` → both `::1` and `127.0.0.1`) since the server
/// may bind only one family — mirrors what tungstenite does on connect.
fn server_reachable(url: &str) -> bool {
    let hostport = url.strip_prefix("ws://").unwrap_or(url);
    let Ok(addrs) = hostport.to_socket_addrs() else {
        return false;
    };
    addrs.into_iter().any(|addr| {
        TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok()
    })
}

/// Spawn the worker thread: load yolo11x on the remote device once, then loop
/// processing frames. Only called after the server is confirmed reachable.
fn spawn_remote_worker(url: String) -> (Sender<FrameMsg>, Receiver<ResultMsg>) {
    let (tx_frame, rx_frame) = unbounded::<FrameMsg>();
    let (tx_res, rx_res) = unbounded::<ResultMsg>();
    std::thread::Builder::new()
        .name("remote-yolo".into())
        .spawn(move || {
            let device = RemoteDevice::new(&url);
            // One-time weight upload to the remote device.
            let model = yolov11::model::yolov11x::load_from_embedded_bytes::<RemoteBackend>(&device);
            let pre = PreprocessConfig {
                input_size: (640, 640),
                ..Default::default()
            };
            let mut post = PostprocessConfig::with_coco_classes();
            post.confidence_threshold = CONFIDENCE;

            while let Ok((data, w, h)) = rx_frame.recv() {
                let Some(rgba) = RgbaImage::from_raw(w, h, data) else {
                    continue;
                };
                let dynimg = DynamicImage::ImageRgba8(rgba);
                let Ok((input, meta)) =
                    preprocess_image_with_config::<RemoteBackend>(&dynimg, &pre, &device)
                else {
                    continue;
                };
                let output = model.forward(input);
                let boxes = yolov11::postprocessing::postprocess(output, &meta, &post)
                    .unwrap_or_default();
                if tx_res.send((boxes, w, h)).is_err() {
                    break; // app dropped the receiver
                }
            }
        })
        .expect("spawn remote-yolo worker");
    (tx_frame, rx_res)
}

/// `R` → run the heavy yolo11x on the remote server (one-shot readback).
#[allow(clippy::too_many_arguments)]
fn trigger_remote_yolo(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    target: Option<Res<ProbeRenderTarget>>,
    mut remote: ResMut<RemoteYolo>,
    mut next_mode: ResMut<NextState<YoloSamplingMode>>,
    time: Res<Time>,
    mut autotest_t: Local<f32>,
    mut autotest_done: Local<bool>,
) {
    // TEMP verification: auto-fire once ~4s in if REMOTE_YOLO_AUTOTEST is set.
    *autotest_t += time.delta_secs();
    let autotest =
        std::env::var("REMOTE_YOLO_AUTOTEST").is_ok() && !*autotest_done && *autotest_t > 4.0;
    if autotest {
        *autotest_done = true;
    }
    if !keys.just_pressed(KeyCode::KeyR) && !autotest {
        return;
    }
    let Some(target) = target else {
        return;
    };
    if remote.busy {
        info!("🛰️  remote YOLO: still working...");
        return;
    }

    // Pre-flight: don't touch burn-remote unless the server is actually up — a
    // failed connection panics inside a tensor destructor and ABORTS the process.
    if !server_reachable(&remote.url) {
        warn!(
            "🛰️  remote YOLO: server not reachable at {} — start it with \
             `cargo run -p remote --bin server --release -- 3000`",
            remote.url
        );
        return;
    }

    if remote.worker.is_none() {
        info!("🛰️  remote YOLO: connecting to {} (one-time yolo11x upload)...", remote.url);
        remote.worker = Some(spawn_remote_worker(remote.url.clone()));
    }

    // Stop the local sampler from overwriting the remote results.
    next_mode.set(YoloSamplingMode::Off);
    remote.busy = true;
    commands
        .spawn(Readback::texture(target.image.clone()))
        .observe(on_remote_readback);
    info!("🛰️  remote YOLO: capturing frame for yolo11x...");
}

/// Readback observer: ship the captured frame to the remote worker.
fn on_remote_readback(
    event: On<ReadbackComplete>,
    mut commands: Commands,
    target: Res<ProbeRenderTarget>,
    remote: Res<RemoteYolo>,
) {
    commands.entity(event.entity).despawn();
    let res = target.resolution;
    let expected = (res.x * res.y * 4) as usize;
    let data: &[u8] = &event;
    if data.len() < expected {
        return;
    }
    if let Some((tx, _)) = remote.worker.as_ref() {
        let _ = tx.send((data[..expected].to_vec(), res.x, res.y));
    }
}

/// Drain finished remote detections into `YoloDetections` (rendered cyan).
fn poll_remote_yolo(
    mut remote: ResMut<RemoteYolo>,
    probe: Query<&GlobalTransform, With<ProbeCamera>>,
    mut detections: ResMut<YoloDetections>,
) {
    let Some((_, rx)) = remote.worker.as_ref() else {
        return;
    };
    match rx.try_recv() {
        Ok((boxes, w, h)) => {
            log_detections("remote/yolo11x", &boxes);
            store(&mut detections, boxes, (w, h), &probe);
            detections.remote = true; // store() resets this; mark after.
            remote.busy = false;
        }
        Err(crossbeam_channel::TryRecvError::Disconnected) => {
            warn!("🛰️  remote YOLO: worker disconnected");
            remote.worker = None;
            remote.busy = false;
        }
        Err(crossbeam_channel::TryRecvError::Empty) => {}
    }
}
