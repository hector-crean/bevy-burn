//! Burn-independent GPU compute lane: hand-written WGSL compute shaders dispatched
//! directly against the shared wgpu device, with output shared straight into the
//! Bevy render pipeline. Complements the Burn/CubeCL inference lanes.

mod outline;

pub use outline::OutlineComputePlugin;
