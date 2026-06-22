//! Event-driven controller for probe cameras in volumetric data scenes.
//!
//! Provides an orbit-style controller with alignment capabilities for
//! positioning a probe camera within a 3D scene. Supports:
//! - Orbit rotation around a focus point (mouse drag)
//! - WASD translation of the focus point
//! - Scroll zoom (distance from focus)
//! - Surface-normal alignment
//! - Canonical orientation snapping (Axial, Sagittal, Coronal)
//! - Slice-step navigation along the view axis
//! - Smooth interpolation for all movements

use super::{CameraControllerSystemSet, ControllerGate, InputLock};
use bevy::{
    input::mouse::{MouseScrollUnit, MouseWheel},
    picking::pointer::{PointerAction, PointerInput},
    prelude::*,
};
use std::{f32::consts::FRAC_PI_2, marker::PhantomData, ops::RangeInclusive};

// ---------------------------------------------------------------------------
// ProbeOrientation
// ---------------------------------------------------------------------------

/// Standard medical imaging orientations for probe alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProbeOrientation {
    /// Superior view — camera above the focus point, looking down.
    Axial,
    /// Lateral view — camera to the right of the focus point.
    Sagittal,
    /// Anterior view — camera in front of the focus point.
    Coronal,
}

impl ProbeOrientation {
    /// Returns the `(yaw, pitch)` angles that place the camera in this
    /// orientation relative to the focus point.
    pub fn yaw_pitch(&self) -> (f32, f32) {
        match self {
            Self::Axial => (0.0, -FRAC_PI_2 * 0.99),
            Self::Sagittal => (FRAC_PI_2, 0.0),
            Self::Coronal => (0.0, 0.0),
        }
    }

    /// Compute a [`Transform`] at `distance` from `target` for this orientation.
    pub fn transform_at(&self, target: Vec3, distance: f32) -> Transform {
        let (yaw, pitch) = self.yaw_pitch();
        let rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
        let offset = rotation * Vec3::new(0.0, 0.0, distance);
        Transform::from_translation(target + offset).with_rotation(rotation)
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

/// Events for controlling the probe camera.
///
/// The crate-level plugin emits these from mouse / keyboard input, but
/// application code can also write them directly (e.g. click-to-align).
#[derive(Event, Message, Debug, Clone)]
pub enum ProbeCameraInputEvent {
    /// Orbit the camera around the focus point.
    Orbit { delta: Vec2 },
    /// Pan the focus point in camera-local screen space.
    Pan { delta: Vec2 },
    /// Translate the focus point along camera-local axes.
    Translate { delta: Vec3 },
    /// Zoom by changing distance from the focus point.
    Zoom { delta: f32 },
    /// Align the probe perpendicular to a surface.
    AlignToSurface { position: Vec3, normal: Vec3 },
    /// Directly set the focus point.
    SetFocus { point: Vec3 },
    /// Snap to a canonical medical imaging orientation.
    SnapOrientation {
        orientation: ProbeOrientation,
        distance: Option<f32>,
    },
    /// Advance/retreat along the current view axis (slice-like navigation).
    /// `delta` is signed: positive = forward into the volume, negative = backward.
    SliceStep { delta: f32 },
}

// ---------------------------------------------------------------------------
// Plugin
// ---------------------------------------------------------------------------

/// Plugin for the probe camera controller.
///
/// Generic over `T: InputLock` so the global lock state is respected.
/// Use [`DefaultCameraSettings`](super::DefaultCameraSettings) when no
/// application-specific settings are needed.
pub struct ProbeCameraControllerPlugin<T: InputLock>(PhantomData<T>);

impl<T: InputLock> Default for ProbeCameraControllerPlugin<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: InputLock + Default> Plugin for ProbeCameraControllerPlugin<T> {
    fn build(&self, app: &mut App) {
        app.init_resource::<T>()
            .add_message::<ProbeCameraInputEvent>()
            .configure_sets(
                Update,
                (
                    CameraControllerSystemSet::InputHandling,
                    CameraControllerSystemSet::ProcessInput
                        .after(CameraControllerSystemSet::InputHandling),
                ),
            )
            .configure_sets(PostUpdate, (CameraControllerSystemSet::UpdateTransform,))
            .add_systems(
                Update,
                (
                    Self::handle_pointer_input,
                    Self::handle_scroll_input,
                    Self::handle_keyboard_input,
                )
                    .chain()
                    .in_set(CameraControllerSystemSet::InputHandling),
            )
            .add_systems(
                Update,
                Self::process_camera_input
                    .in_set(CameraControllerSystemSet::ProcessInput),
            )
            .add_systems(
                PostUpdate,
                Self::update_camera_transform
                    .in_set(CameraControllerSystemSet::UpdateTransform),
            );
    }
}

// ---------------------------------------------------------------------------
// Systems
// ---------------------------------------------------------------------------

impl<T: InputLock> ProbeCameraControllerPlugin<T> {
    fn handle_pointer_input(
        mut pointer_events: MessageReader<PointerInput>,
        mouse_input: Res<ButtonInput<MouseButton>>,
        mut camera_events: MessageWriter<ProbeCameraInputEvent>,
        camera_query: Query<(&ProbeCameraController, Option<&ControllerGate>)>,
        settings: Res<T>,
    ) {
        if settings.is_locked() {
            return;
        }

        let Some((controller, gate)) = camera_query.iter().next() else {
            return;
        };
        if !gate.copied().unwrap_or_default().allows_input() {
            return;
        }

        for event in pointer_events.read() {
            if let PointerAction::Move { delta } = event.action {
                if mouse_input.pressed(controller.orbit_button) {
                    camera_events.write(ProbeCameraInputEvent::Orbit { delta });
                } else if mouse_input.pressed(controller.pan_button) {
                    camera_events.write(ProbeCameraInputEvent::Pan { delta });
                }
            }
        }
    }

    fn handle_scroll_input(
        mut scroll_events: MessageReader<MouseWheel>,
        mut camera_events: MessageWriter<ProbeCameraInputEvent>,
        camera_query: Query<(&ProbeCameraController, Option<&ControllerGate>)>,
        settings: Res<T>,
    ) {
        if settings.is_locked() {
            return;
        }

        let Some((_controller, gate)) = camera_query.iter().next() else {
            return;
        };
        if !gate.copied().unwrap_or_default().allows_input() {
            return;
        }

        let mut total_delta = 0.0;
        for event in scroll_events.read() {
            total_delta += event.y
                * match event.unit {
                    MouseScrollUnit::Line => 1.0,
                    MouseScrollUnit::Pixel => 0.01,
                };
        }

        if total_delta != 0.0 {
            camera_events.write(ProbeCameraInputEvent::Zoom { delta: total_delta });
        }
    }

    fn handle_keyboard_input(
        keyboard: Res<ButtonInput<KeyCode>>,
        time: Res<Time>,
        mut camera_events: MessageWriter<ProbeCameraInputEvent>,
        camera_query: Query<(&ProbeCameraController, Option<&ControllerGate>)>,
        settings: Res<T>,
    ) {
        if settings.is_locked() {
            return;
        }

        let Some((controller, gate)) = camera_query.iter().next() else {
            return;
        };
        if !gate.copied().unwrap_or_default().allows_input() {
            return;
        }

        let mut velocity = Vec3::ZERO;
        if keyboard.pressed(KeyCode::KeyW) {
            velocity.z += 1.0;
        }
        if keyboard.pressed(KeyCode::KeyS) {
            velocity.z -= 1.0;
        }
        if keyboard.pressed(KeyCode::KeyA) {
            velocity.x -= 1.0;
        }
        if keyboard.pressed(KeyCode::KeyD) {
            velocity.x += 1.0;
        }
        if keyboard.pressed(KeyCode::Space) {
            velocity.y += 1.0;
        }
        if keyboard.pressed(KeyCode::ControlLeft) {
            velocity.y -= 1.0;
        }

        if velocity != Vec3::ZERO {
            let delta = velocity.normalize() * controller.translate_speed * time.delta_secs();
            camera_events.write(ProbeCameraInputEvent::Translate { delta });
        }
    }

    fn process_camera_input(
        mut events: MessageReader<ProbeCameraInputEvent>,
        mut camera_query: Query<(&mut ProbeCameraController, &Transform)>,
        time: Res<Time>,
    ) {
        let Ok((mut controller, transform)) = camera_query.single_mut() else {
            return;
        };
        let dt = time.delta_secs();

        for event in events.read() {
            match event {
                ProbeCameraInputEvent::Orbit { delta } => {
                    controller.apply_orbit(*delta, dt);
                }
                ProbeCameraInputEvent::Pan { delta } => {
                    controller.apply_pan(*delta, transform, dt);
                }
                ProbeCameraInputEvent::Translate { delta } => {
                    controller.apply_translate(*delta, transform);
                }
                ProbeCameraInputEvent::Zoom { delta } => {
                    controller.apply_zoom(*delta);
                }
                ProbeCameraInputEvent::AlignToSurface { position, normal } => {
                    controller.align_to_surface(*position, *normal);
                }
                ProbeCameraInputEvent::SetFocus { point } => {
                    controller.target_focus = *point;
                }
                ProbeCameraInputEvent::SnapOrientation {
                    orientation,
                    distance,
                } => {
                    let dist = distance.unwrap_or(controller.target_distance);
                    controller.snap_to_orientation(*orientation, dist);
                }
                ProbeCameraInputEvent::SliceStep { delta } => {
                    controller.apply_slice_step(*delta);
                }
            }
        }
    }

    fn update_camera_transform(
        mut camera_query: Query<(
            &mut ProbeCameraController,
            &mut Transform,
            Option<&ControllerGate>,
        )>,
        settings: Res<T>,
        time: Res<Time>,
    ) {
        if settings.is_locked() {
            return;
        }

        for (mut controller, mut transform, gate) in camera_query.iter_mut() {
            if gate.copied().unwrap_or_default().allows_transform_update() {
                controller.update_smooth(time.delta_secs());
                *transform = controller.generate_transform();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

/// Probe camera controller component.
///
/// Orbits around a [`focus_point`](Self::focus_point) at a given
/// [`distance`](Self::distance), with smooth interpolation on all axes.
/// Supports orbit, pan, translate, zoom, slice-step, and alignment operations
/// via [`ProbeCameraInputEvent`].
#[derive(Component)]
pub struct ProbeCameraController {
    /// The world-space point the camera orbits around.
    pub focus_point: Vec3,
    /// Current distance from the focus point.
    pub distance: f32,
    /// Allowable distance range.
    pub distance_range: RangeInclusive<f32>,
    /// Horizontal rotation angle (yaw) around the focus.
    pub yaw: f32,
    /// Vertical rotation angle (pitch) around the focus.
    pub pitch: f32,
    /// Allowable pitch range.
    pub pitch_range: RangeInclusive<f32>,
    /// Translation speed for WASD movement (world units / sec).
    pub translate_speed: f32,
    /// Orbit sensitivity multiplier.
    pub orbit_sensitivity: f32,
    /// Pan sensitivity multiplier.
    pub pan_sensitivity: f32,
    /// Zoom sensitivity multiplier.
    pub zoom_sensitivity: f32,
    /// World-unit spacing per `SliceStep { delta: 1.0 }`.
    pub slice_spacing: f32,
    /// Smoothing factor (0.0 = no smoothing, 1.0 = instant).
    pub smoothing: f32,
    /// Mouse button for orbiting.
    pub orbit_button: MouseButton,
    /// Mouse button for panning.
    pub pan_button: MouseButton,
    // -- smoothing targets (private) --
    target_yaw: f32,
    target_pitch: f32,
    target_distance: f32,
    target_focus: Vec3,
}

impl Default for ProbeCameraController {
    fn default() -> Self {
        Self {
            focus_point: Vec3::ZERO,
            distance: 5.0,
            distance_range: 0.5..=50.0,
            yaw: 0.0,
            pitch: FRAC_PI_2 * 0.3,
            pitch_range: -FRAC_PI_2 * 0.99..=FRAC_PI_2 * 0.99,
            translate_speed: 3.0,
            orbit_sensitivity: 1.0,
            pan_sensitivity: 1.0,
            zoom_sensitivity: 1.0,
            slice_spacing: 0.01,
            smoothing: 0.85,
            orbit_button: MouseButton::Left,
            pan_button: MouseButton::Right,
            target_yaw: 0.0,
            target_pitch: FRAC_PI_2 * 0.3,
            target_distance: 5.0,
            target_focus: Vec3::ZERO,
        }
    }
}

impl ProbeCameraController {
    /// Create a new controller focused on `focus_point` at the given `distance`.
    pub fn new(focus_point: Vec3, distance: f32) -> Self {
        Self {
            focus_point,
            distance,
            target_focus: focus_point,
            target_distance: distance,
            ..Default::default()
        }
    }

    /// Initialise from an existing [`Transform`], deriving yaw / pitch / distance.
    pub fn from_transform(transform: &Transform, focus_point: Vec3) -> Self {
        let offset = transform.translation - focus_point;
        let distance = offset.length().max(0.1);
        let (yaw, pitch) = direction_to_yaw_pitch(offset);

        Self {
            focus_point,
            distance,
            yaw,
            pitch,
            target_yaw: yaw,
            target_pitch: pitch,
            target_distance: distance,
            target_focus: focus_point,
            ..Default::default()
        }
    }

    /// Generate the camera [`Transform`] from the current orbit parameters.
    ///
    /// Uses the rotation quaternion directly rather than `looking_at` to avoid
    /// gimbal-lock issues when the camera is near the poles (e.g. axial views).
    pub fn generate_transform(&self) -> Transform {
        let rotation = Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0);
        let offset = rotation * Vec3::new(0.0, 0.0, self.distance);
        Transform::from_translation(self.focus_point + offset).with_rotation(rotation)
    }

    /// Align the probe perpendicular to a surface at `hit_point`.
    ///
    /// The camera will be repositioned so that it looks along `-normal`
    /// towards the surface, at the current distance from `hit_point`.
    pub fn align_to_surface(&mut self, hit_point: Vec3, normal: Vec3) {
        let direction = normal.normalize_or_zero();
        if direction == Vec3::ZERO {
            return;
        }
        let (yaw, pitch) = direction_to_yaw_pitch(direction);
        self.target_focus = hit_point;
        self.target_yaw = yaw;
        self.target_pitch = pitch;
    }

    /// Set the target focus point (subject to smoothing).
    pub fn set_focus(&mut self, point: Vec3) {
        self.target_focus = point;
    }

    /// Snap to a canonical orientation, preserving the current focus point.
    pub fn snap_to_orientation(&mut self, orientation: ProbeOrientation, distance: f32) {
        let (yaw, pitch) = orientation.yaw_pitch();
        self.target_yaw = yaw;
        self.target_pitch = pitch;
        self.target_distance = distance;
    }

    /// Instantly move the controller to match `transform`, with no smoothing.
    ///
    /// Assumes the camera is focused on a point at the current distance
    /// along the camera's forward direction.
    pub fn teleport_to(&mut self, transform: &Transform) {
        let forward = transform.forward();
        let focus = transform.translation + forward * self.distance;
        let offset = transform.translation - focus;
        let distance = offset.length().max(0.1);
        let (yaw, pitch) = direction_to_yaw_pitch(offset);

        self.focus_point = focus;
        self.target_focus = focus;
        self.distance = distance;
        self.target_distance = distance;
        self.yaw = yaw;
        self.target_yaw = yaw;
        self.pitch = pitch;
        self.target_pitch = pitch;
    }

    // -- internal mutation helpers --

    fn apply_orbit(&mut self, delta: Vec2, dt: f32) {
        self.target_yaw -= delta.x * self.orbit_sensitivity * dt;
        self.target_pitch = (self.target_pitch - delta.y * self.orbit_sensitivity * dt)
            .clamp(*self.pitch_range.start(), *self.pitch_range.end());
    }

    fn apply_pan(&mut self, delta: Vec2, transform: &Transform, dt: f32) {
        let right = transform.right();
        let up = transform.up();
        let pan_vector =
            (right * -delta.x + up * delta.y) * self.pan_sensitivity * dt * (self.distance * 0.1);
        self.target_focus += pan_vector;
    }

    fn apply_translate(&mut self, delta: Vec3, transform: &Transform) {
        let right = transform.right();
        let forward = transform.forward();
        let world_delta = right * delta.x + Vec3::Y * delta.y + forward * delta.z;
        self.target_focus += world_delta;
    }

    fn apply_zoom(&mut self, delta: f32) {
        let zoom_factor = 1.0 + delta * self.zoom_sensitivity * 0.1;
        self.target_distance = (self.target_distance / zoom_factor)
            .clamp(*self.distance_range.start(), *self.distance_range.end());
    }

    /// Move the focus point along the camera's current forward direction.
    fn apply_slice_step(&mut self, delta: f32) {
        let rotation = Quat::from_euler(EulerRot::YXZ, self.target_yaw, self.target_pitch, 0.0);
        let forward = rotation * Vec3::NEG_Z;
        self.target_focus += forward * delta * self.slice_spacing;
    }

    fn update_smooth(&mut self, dt: f32) {
        let lerp_factor = 1.0 - (1.0 - self.smoothing).powf(dt * 60.0);
        self.yaw += (self.target_yaw - self.yaw) * lerp_factor;
        self.pitch += (self.target_pitch - self.pitch) * lerp_factor;
        self.distance += (self.target_distance - self.distance) * lerp_factor;
        self.focus_point = self.focus_point.lerp(self.target_focus, lerp_factor);
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert a direction vector (from focus to camera) into `(yaw, pitch)`.
fn direction_to_yaw_pitch(direction: Vec3) -> (f32, f32) {
    let d = direction.normalize_or_zero();
    if d == Vec3::ZERO {
        return (0.0, 0.0);
    }
    let yaw = d.x.atan2(d.z);
    let pitch = (-d.y).asin();
    (yaw, pitch)
}
