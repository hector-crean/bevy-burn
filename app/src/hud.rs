//! On-screen controls/hints overlay (like the physicsx app's toolbar hints),
//! showing key bindings and the live state of each mode.

use bevy::prelude::*;

use crate::camera_control::ControlTarget;
use crate::probe_input::ProbePoints;
use crate::probe_scene::InferenceMethod;
use crate::yolo::{YoloInput, YoloSamplingMode};

#[derive(Component)]
struct HudText;

pub struct HudPlugin;

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_hud)
            .add_systems(Update, update_hud);
    }
}

fn setup_hud(mut commands: Commands) {
    commands.spawn((
        HudText,
        Text::new(""),
        TextFont {
            font_size: FontSize::Px(13.0),
            ..default()
        },
        TextColor(Color::srgba(0.9, 0.95, 1.0, 0.95)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(12.0),
            bottom: Val::Px(12.0),
            padding: UiRect::all(Val::Px(8.0)),
            border_radius: BorderRadius::all(Val::Px(6.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.05, 0.05, 0.08, 0.72)),
    ));
}

#[allow(clippy::too_many_arguments)]
fn update_hud(
    mode: Res<State<YoloSamplingMode>>,
    input: Res<YoloInput>,
    method: Res<InferenceMethod>,
    target: Res<ControlTarget>,
    points: Res<ProbePoints>,
    mut q: Query<&mut Text, With<HudText>>,
) {
    let Ok(mut text) = q.single_mut() else {
        return;
    };
    *text = Text::new(format!(
        "— Controls —\n\
         C   camera control: {camera}\n\
         V   YOLO sampling: {sampling}\n\
         Y   take snapshot (one-shot)\n\
         R   remote YOLO (heavy yolo11x, cyan)\n\
         B   YOLO input: {input}\n\
         M   Sobel inference: {method}\n\
         O   WGSL outline overlay (compute lane)\n\
         F   align main → probe\n\
         Click screen  add input point  ({points})\n\
         S   segment (MobileSAM) from points\n\
         X   clear points + mask\n\
         P   save screenshot",
        camera = target.label(),
        sampling = mode.get().label(),
        input = input.label(),
        method = method.label(),
        points = points.0.len(),
    ));
}
