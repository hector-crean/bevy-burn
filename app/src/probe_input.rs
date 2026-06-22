//! The near plane as an **interactive input surface**.
//!
//! Left-click the probe "screen" to drop an input point. The picked world
//! position (from mesh picking) is converted to the probe frame's UV / pixel
//! coordinates via the same near-plane screen basis the overlay uses — i.e. a
//! click in 3D becomes a 2D coordinate on the probe's rendered view. These points
//! are the foundation for prompt-driven models (e.g. SAM point/box prompts).
//!
//! Points are drawn as gizmo markers on the screen (VIZ layer, so they don't feed
//! back into the probe's own render target). `X` clears them.

use bevy::picking::events::{Click, Pointer};
use bevy::picking::pointer::PointerButton;
use bevy::prelude::*;

use crate::probe_camera::near_plane::ToNearPlane;
use crate::probe_camera::traits::ProjectionClipPlaneExt;
use crate::probe_scene::{ProbeCamera, ProbeRenderTarget, ProbeScreen};

const SCREEN_DISTANCE: f32 = 3.0; // must match probe_scene.rs

/// One input point on the probe's view.
#[derive(Clone, Copy, Debug)]
pub struct ProbePoint {
    /// Normalized [0,1] coordinate on the probe frame (origin top-left).
    pub uv: Vec2,
    /// Pixel coordinate on the probe render target.
    pub pixel: Vec2,
}

/// Input points placed on the near-plane surface (e.g. future SAM prompts).
#[derive(Resource, Default)]
pub struct ProbePoints(pub Vec<ProbePoint>);

pub struct ProbeInputPlugin;

impl Plugin for ProbeInputPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ProbePoints>()
            .add_systems(
                Startup,
                attach_screen_observer.after(crate::probe_scene::setup_scene),
            )
            .add_systems(Update, (clear_points, draw_points));
    }
}

/// The probe-screen plane basis (center + right/up axes + half-extents in world).
struct ScreenBasis {
    center: Vec3,
    right: Vec3,
    up: Vec3,
    half: Vec2,
    normal: Vec3,
}

impl ScreenBasis {
    fn from_probe(camera: &Camera, gt: &GlobalTransform, proj: &Projection) -> Option<Self> {
        let near = camera.to_near_plane(gt, proj).ok()?;
        let near_dist = proj.near_distance()?;
        let scale = SCREEN_DISTANCE / near_dist;
        Some(Self {
            center: gt.translation() + near.normal * SCREEN_DISTANCE,
            right: gt.right().as_vec3(),
            up: gt.up().as_vec3(),
            half: near.half_extents * scale,
            normal: near.normal,
        })
    }

    /// World point on the screen → frame UV (origin top-left).
    fn world_to_uv(&self, world: Vec3) -> Vec2 {
        let rel = world - self.center;
        Vec2::new(
            0.5 + rel.dot(self.right) / (2.0 * self.half.x),
            0.5 - rel.dot(self.up) / (2.0 * self.half.y),
        )
    }

    /// Frame UV → world point on the screen.
    fn uv_to_world(&self, uv: Vec2) -> Vec3 {
        self.center
            + self.right * ((uv.x - 0.5) * 2.0 * self.half.x)
            + self.up * ((0.5 - uv.y) * 2.0 * self.half.y)
    }
}

fn attach_screen_observer(mut commands: Commands, screen: Query<Entity, With<ProbeScreen>>) {
    if let Ok(e) = screen.single() {
        commands.entity(e).observe(on_screen_click);
    }
}

/// Left-click on the screen → record a UV/pixel input point.
fn on_screen_click(
    event: On<Pointer<Click>>,
    probe: Query<(&Camera, &GlobalTransform, &Projection), With<ProbeCamera>>,
    target: Option<Res<ProbeRenderTarget>>,
    mut points: ResMut<ProbePoints>,
) {
    if event.event.button != PointerButton::Primary {
        return;
    }
    let Some(world) = event.event.hit.position else {
        return; // backend didn't report a world hit
    };
    let Ok((camera, gt, proj)) = probe.single() else {
        return;
    };
    let Some(basis) = ScreenBasis::from_probe(camera, gt, proj) else {
        return;
    };

    let uv = basis.world_to_uv(world);
    if !(0.0..=1.0).contains(&uv.x) || !(0.0..=1.0).contains(&uv.y) {
        return; // click landed off the image area
    }
    let res = target.map(|t| t.resolution).unwrap_or(UVec2::splat(640));
    let pixel = Vec2::new(uv.x * res.x as f32, uv.y * res.y as f32);

    points.0.push(ProbePoint { uv, pixel });
    info!(
        "📍 probe input point: uv=({:.3}, {:.3}) pixel=({:.0}, {:.0}) [{} total]",
        uv.x,
        uv.y,
        pixel.x,
        pixel.y,
        points.0.len()
    );
}

/// `X` clears all input points.
fn clear_points(keys: Res<ButtonInput<KeyCode>>, mut points: ResMut<ProbePoints>) {
    if keys.just_pressed(KeyCode::KeyX) && !points.0.is_empty() {
        points.0.clear();
        info!("📍 cleared probe input points");
    }
}

/// Draw each input point as a crosshair + box marker on the screen plane.
fn draw_points(
    mut gizmos: Gizmos,
    points: Res<ProbePoints>,
    probe: Query<(&Camera, &GlobalTransform, &Projection), With<ProbeCamera>>,
) {
    if points.0.is_empty() {
        return;
    }
    let Ok((camera, gt, proj)) = probe.single() else {
        return;
    };
    let Some(basis) = ScreenBasis::from_probe(camera, gt, proj) else {
        return;
    };

    let color = Color::srgb(0.2, 1.0, 0.45);
    let s = basis.half.x * 0.03;
    let _ = basis.normal;
    for p in &points.0 {
        let w = basis.uv_to_world(p.uv);
        // crosshair
        gizmos.line(w - basis.right * s * 1.5, w + basis.right * s * 1.5, color);
        gizmos.line(w - basis.up * s * 1.5, w + basis.up * s * 1.5, color);
        // small box
        let corners = [
            w - basis.right * s - basis.up * s,
            w + basis.right * s - basis.up * s,
            w + basis.right * s + basis.up * s,
            w - basis.right * s + basis.up * s,
        ];
        gizmos.linestrip([corners[0], corners[1], corners[2], corners[3], corners[0]], color);
    }
}
