# Architecture — module map & probe-camera pipeline

How the `app/` crate is wired. For the *why* of the shared-device / no-readback design see
[`GPU_COMPUTE_SHARING.md`](GPU_COMPUTE_SHARING.md); for the frame-handoff approach comparison
(readback vs GPU-copy vs zero-copy) see [`DEVICE_INTEROP.md`](DEVICE_INTEROP.md).

## High level

```
┌──────────────────────────── Bevy App ────────────────────────────┐
│  ECS · render graph · input · scene                               │
└───────────────┬───────────────────────────────┬──────────────────┘
                │   one shared wgpu::Device       │
        Bevy renderer  ◄──── (29.x, one VRAM pool) ────►  Burn (ML / CubeCL)
                │                                 │
                └──────────────► GPU hardware ◄───┘
```

Both frameworks resolve to the **same `wgpu` crate version**, so Bevy's live
device/queue/adapter/instance can be handed straight to Burn. `BurnSharingPlugin`
(`device_sharing.rs`, in `Plugin::finish`) reads those handles from the render sub-app and
registers them with Burn via `init_device`, producing the `BurnDevice` resource. Every interop
tensor must be allocated with `BurnDevice` (not `Default`, which would spin up a *separate*
device and defeat sharing).

## The probe-camera pipeline

A secondary **probe camera** renders the scene into an offscreen texture; that frame is the
input to inference; results are drawn back over the main view.

```
ProbeCamera ─► renders to Handle<Image> (ProbeRenderTarget)
            ─► interop backend turns the texture into a Burn tensor on the shared device
                  ├─ GPU-copy  (gpu_copy.rs, primary): copy_texture_to_buffer → tensor buffer, no CPU
                  └─ readback  (readback.rs, fallback): Readback::texture → CPU bytes → tensor   [toggle M]
            ─► model runs on BurnDevice
                  ├─ Sobel edge CNN (neural_rendering.rs) → InferenceResults
                  ├─ YOLOv11 (yolo.rs) → detections → gizmo boxes
                  └─ MobileSAM (sam.rs) → mask → overlay texture
            ─► HUD (hud.rs) shows live state + controls
```

`NearPlane` (`probe_camera/`) is the probe's image plane *inside* the 3D scene — a "screen
within the scene" the probe samples and that the user clicks on to drop SAM prompt points.

## Module map (`app/src/`)

| Module | Role |
|---|---|
| `main.rs` | plugin wiring & asset root |
| `device_sharing.rs` | register Bevy's wgpu device with Burn → `BurnDevice` (`BurnSharingPlugin`) |
| `probe_scene.rs` | scene setup, `ProbeCamera`/`ProbeRenderTarget`, `InferenceResults`, `InferenceMethod` toggle (`M`) |
| `probe_camera/` | ported orbit + probe controllers, `NearPlane` geometry, camera/projection traits |
| `camera_control.rs` | switch control main ↔ probe (`C`), align main → probe (`F`) |
| `probe_input.rs` | near-plane clicks → UV/pixel points (`X` clears) |
| `gpu_copy.rs` | **primary** interop backend — GPU-resident `copy_texture_to_buffer` |
| `readback.rs` | **fallback** interop backend — GPU→CPU→GPU readback |
| `zero_copy.rs` | startup proof-of-concept: logs the Burn tensor's `wgpu::Buffer` facts (not in the inference loop) |
| `neural_rendering.rs` | Sobel `EdgeDetector` CNN — the reference interop workload |
| `texture_inference.rs` | texture↔tensor helper utilities |
| `yolo.rs` | `YoloPlugin` — YOLOv11 detection, local GPU-resident or remote (`V`/`Y`/`R`/`B`) |
| `sam.rs` | `SamPlugin` — MobileSAM point-prompt segmentation (`S`) |
| `hud.rs` | on-screen controls/state overlay (authoritative control list) |

## Plugin wiring order (`main.rs`)

`BurnSharingPlugin` (device, in `finish`) → `ProbeCameraControllerPlugin` →
`MainCameraControlPlugin` → `YoloPlugin` → `ProbeInputPlugin` → `SamPlugin` → `HudPlugin` →
`GpuCopyPlugin` + `ReadbackInferencePlugin` (swappable via the `InferenceMethod` resource).

## Controls

See the [README controls table](../README.md#controls) — the live source of truth is
`hud.rs`.

## References

[wgpu](https://wgpu.rs/) · [Bevy rendering](https://bevyengine.org/learn/) ·
[Burn](https://burn.dev/book/overview)
