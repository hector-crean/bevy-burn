//! Switchable camera control: orbit the **main** camera (via the ported
//! `OrbitCameraController`) or drive the **probe** camera (via
//! `ProbeCameraController`). Toggle with `C`.
//!
//! Also: **double-click the probe's near-plane "screen"** to snap the main camera
//! into alignment with the probe (look through the probe's eye) — useful for then
//! drawing/clicking on the near plane where inference is rendered.
//!
//! Each controller is a distinct component type with its own `InputLock`
//! (`ProbeCameraController` uses `DefaultCameraSettings`; the main camera's
//! `OrbitCameraController` uses [`MainCameraLock`]), so switching just flips which
//! lock is engaged — the two never fight over the mouse.

use bevy::picking::mesh_picking::MeshPickingPlugin;
use bevy::prelude::*;

use crate::probe_camera::{
    DefaultCameraSettings, InputLock, OrbitCameraController, OrbitCameraControllerPlugin,
    ProbeCameraController,
};
use crate::probe_scene::MainCamera;

/// Which camera the mouse currently controls.
#[derive(Resource, Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ControlTarget {
    /// Drive the probe camera. Default.
    #[default]
    Probe,
    /// Orbit the main/player camera.
    Main,
}

impl ControlTarget {
    pub fn label(&self) -> &'static str {
        match self {
            ControlTarget::Probe => "probe",
            ControlTarget::Main => "main",
        }
    }
}

/// Independent input lock for the main camera's `OrbitCameraController`.
/// Starts **locked** because the probe is the default control target.
#[derive(Resource, Clone)]
pub struct MainCameraLock {
    pub locked: bool,
}

impl Default for MainCameraLock {
    fn default() -> Self {
        Self { locked: true }
    }
}

impl InputLock for MainCameraLock {
    fn is_locked(&self) -> bool {
        self.locked
    }
    fn lock(&mut self) {
        self.locked = true;
    }
    fn unlock(&mut self) {
        self.locked = false;
    }
}

pub struct MainCameraControlPlugin;

impl Plugin for MainCameraControlPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MeshPickingPlugin)
            .add_plugins(OrbitCameraControllerPlugin::<MainCameraLock>::default())
            .init_resource::<ControlTarget>()
            .add_systems(
                Startup,
                attach_main_control.after(crate::probe_scene::setup_scene),
            )
            .add_systems(
                Update,
                (toggle_control_target, sync_input_locks, align_to_probe),
            );
    }
}

/// After the scene is built: give the main camera an `OrbitCameraController`
/// matching its initial pose.
fn attach_main_control(
    mut commands: Commands,
    main: Query<(Entity, &Transform), With<MainCamera>>,
) {
    if let Ok((entity, tf)) = main.single() {
        let center = Vec3::ZERO;
        let distance = (tf.translation - center).length().max(0.1);
        commands
            .entity(entity)
            .insert(OrbitCameraController::new(distance, center, *tf));
    }
}

/// `C` toggles which camera the mouse controls.
fn toggle_control_target(keys: Res<ButtonInput<KeyCode>>, mut target: ResMut<ControlTarget>) {
    if keys.just_pressed(KeyCode::KeyC) {
        *target = match *target {
            ControlTarget::Probe => ControlTarget::Main,
            ControlTarget::Main => ControlTarget::Probe,
        };
        info!("🎮 camera control → {}", target.label());
    }
}

/// Engage exactly one controller's lock based on the active target.
fn sync_input_locks(
    target: Res<ControlTarget>,
    mut probe_lock: ResMut<DefaultCameraSettings>,
    mut main_lock: ResMut<MainCameraLock>,
) {
    let main_active = *target == ControlTarget::Main;
    probe_lock.locked = main_active; // lock the probe while the main is active
    main_lock.locked = !main_active; // and vice versa
}

/// Press `F` → snap the main camera onto the probe's eye and hand it control.
/// (Was double-click; moved to a key so left-click is free for near-plane input.)
fn align_to_probe(
    keys: Res<ButtonInput<KeyCode>>,
    probe: Query<&ProbeCameraController>,
    mut orbit: Query<&mut OrbitCameraController>,
    mut target: ResMut<ControlTarget>,
) {
    if !keys.just_pressed(KeyCode::KeyF) {
        return;
    }
    let Ok(probe) = probe.single() else {
        return;
    };
    let Ok(mut orbit) = orbit.single_mut() else {
        return;
    };
    // Both controllers share the same YXZ orbit math, so probe params map directly.
    orbit.snap_to(probe.focus_point, probe.yaw, probe.pitch, probe.distance);
    *target = ControlTarget::Main;
    info!("🎯 main camera aligned to probe (F)");
}
