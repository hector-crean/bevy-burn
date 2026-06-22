//! Probe camera: a self-contained subset ported from
//! `physicsx/crates/bild_camera`.
//!
//! Contains the orbit-style `ProbeCameraController` (with medical-imaging
//! orientation snapping), the `NearPlane` geometry ("a screen within the 3D
//! scene", where the probe samples), and the camera/projection extension traits
//! the near-plane math relies on.
//!
//! Only the pieces needed for the probe camera are included — the field-slice /
//! sampling compute pipelines and the pan-orbit / slice controllers from the
//! original crate are intentionally left out.

pub mod near_plane;
pub mod orbit_controller;
pub mod probe_controller;
pub mod traits;

pub use near_plane::NearPlane;
pub use orbit_controller::{OrbitCameraController, OrbitCameraControllerPlugin};
pub use probe_controller::{
    ProbeCameraController, ProbeCameraControllerPlugin, ProbeCameraInputEvent, ProbeOrientation,
};
pub use traits::{CameraNearPlaneExt, ProjectionClipPlaneExt};

use bevy::prelude::*;

/// System sets for camera controller ordering.
#[derive(SystemSet, Clone, Debug, Hash, PartialEq, Eq)]
pub enum CameraControllerSystemSet {
    /// Input handling (reads pointer/scroll events)
    InputHandling,
    /// Process camera input events
    ProcessInput,
    /// Update camera transform (runs last, after all interactions)
    UpdateTransform,
}

/// Global resource gating input handlers based on external pointer ownership.
///
/// When locked, all camera controller input handlers (mouse, keyboard, scroll)
/// are suppressed.
pub trait InputLock: Resource + Clone + Send + Sync + 'static {
    fn is_locked(&self) -> bool;
    fn lock(&mut self);
    fn unlock(&mut self);
}

/// Default implementation for when no specific settings are needed.
#[derive(Resource, Clone, Default)]
pub struct DefaultCameraSettings {
    pub locked: bool,
}

impl InputLock for DefaultCameraSettings {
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

/// Per-entity gate controlling whether a camera controller's input handlers
/// and transform update systems run.
#[derive(Component, Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum ControllerGate {
    /// Input handlers AND transform updates both run.
    #[default]
    Active,
    /// Built-in input handlers are blocked, but transform updates still run.
    InputOnly,
    /// Fully frozen: no input, no transform updates.
    Frozen,
}

impl ControllerGate {
    /// Returns `true` when built-in input handlers should process events.
    pub fn allows_input(&self) -> bool {
        *self == Self::Active
    }

    /// Returns `true` when the transform update system should run.
    pub fn allows_transform_update(&self) -> bool {
        *self != Self::Frozen
    }
}
