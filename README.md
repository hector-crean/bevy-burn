# bevy-burn — shared-WebGPU ML inference on rendered frames

Run **Burn** machine-learning inference on frames **Bevy** rendered, *without moving the
pixels off the GPU*. Bevy (renderer) and Burn (ML) share **one `wgpu` device and one VRAM
pool**, so a rendered texture and a model's input tensor are mutually addressable. The frame
is handed to the model with a single on-card `copy_texture_to_buffer` — no CPU readback, no
PCIe transfer, no pipeline stall.

Burn imports models from **ONNX** and runs them on that same wgpu backend, so detection /
segmentation / a Sobel edge CNN all execute GPU-resident. The longer-term goal is symmetric:
write inference results into a buffer the renderer samples **directly**, closing the round-trip
on the output side too (designed, partly pending — see [status](#status)).

## The idea in two pictures

Naive ("readback") — routes every frame through the CPU even though producer and consumer are
the same GPU:

```
Bevy render ─► texture (VRAM) ─► copy to mappable buffer ─► map to system RAM
                                                          ─► re-upload to VRAM ─► Burn reads
              └────────── crosses the CPU/PCIe boundary twice + a GPU stall ──────────┘
```

GPU-resident (what this repo does by default) — everything stays on-card:

```
Bevy render ─► texture (VRAM) ─► [same-device copy_texture_to_buffer] ─► Burn tensor's buffer (VRAM)
                                 (one device, one queue, no CPU involvement)
```

Producer and consumer are the *same device and queue*, so the copy and the model's reads are
just ordered commands on one timeline. The CPU never blocks; nothing crosses the bus.

## What it does today

A 3D scene with a **probe camera** that renders to a texture; that frame feeds Burn models on
the shared device, and results are drawn back over the main view:

![bevy-burn running: a 3D scene with a probe camera rendering to a texture, the GPU-copy inference HUD, and live YOLOv11 detections drawn back over the view](assets/Screenshot%202026-06-22%20at%2016.07.13.png)

- **Sobel edge CNN** — the reference interop workload (`neural_rendering.rs`), swappable
  between the GPU-copy and readback backends with **`M`** to A/B-verify they match.
- **YOLOv11 object detection** (`models/yolov11`, ONNX) — `yolo11n` runs locally
  GPU-resident; the heavy `yolo11x` is routed to a remote compute server (`burn-remote`).
- **MobileSAM point-prompt segmentation** (`models/mobilesam`, ONNX) — click to drop points,
  `S` to segment.
- **WGSL compute outline — a Burn-independent lane** (`app/src/compute/`,
  `assets/shaders/outline.wgsl`) — a hand-written compute shader does Sobel edge detection on
  the probe frame on the *same* shared wgpu device (no Burn, no CubeCL), and writes the result
  into a storage texture a UI panel samples **directly** — compute→render, no CPU readback.
  Toggle with **`O`**; A/B it against the Burn Sobel CNN with **`M`**.

## Status

| Concern | State |
|---|---|
| Shared wgpu device (Bevy ↔ Burn, one VRAM pool) | ✅ implemented (`device_sharing.rs`) |
| Input: rendered frame → tensor, **no CPU round-trip** (primary) | ✅ implemented (`gpu_copy.rs`) |
| Input: readback fallback (GPU→CPU→GPU), swappable with `M` | ✅ implemented (`readback.rs`) |
| Heavy models off-device via network | ✅ implemented (`remote/`, `burn-remote`) |
| Burn-independent WGSL compute lane (hand-written kernels on the shared device) | ✅ implemented (`app/src/compute/`, `assets/shaders/outline.wgsl`) |
| **Output: result buffer → renderer with no round-trip** | 🟡 partial — the WGSL outline lane writes a storage texture a UI panel samples directly (no readback); dense **Burn** output (SAM mask) still round-trips, see [`docs/GPU_COMPUTE_SHARING.md` § "The return trip"](docs/GPU_COMPUTE_SHARING.md) |
| True zero-copy (wrap Bevy's texture *as* a tensor, no copy at all) | ❌ not feasible without forking CubeCL; see [`docs/DEVICE_INTEROP.md` §C](docs/DEVICE_INTEROP.md) |

We say **"GPU-resident, no CPU round-trip"** rather than "zero-copy": there is still one cheap
on-card copy. The expensive thing — the CPU round-trip and the stall it forces — is gone.

## Quickstart

```bash
cargo run            # builds the workspace and launches the app
```

Requirements:
- **A local Bevy checkout on git-main** (wgpu 29). The workspace `Cargo.toml` points `bevy`
  at a local path because device sharing needs Bevy and Burn on the *same* wgpu version, which
  the published crates.io Bevy doesn't yet provide. Adjust that path to your checkout.
- **ONNX weights.** `yolo11n`/`yolo11x` are fetched, not committed —
  `models/yolov11/scripts/download.sh`. MobileSAM weights ship in `models/mobilesam/assets/`.

## Controls

| Key | Action |
|---|---|
| `C` | switch camera control (main ↔ probe) |
| `V` | YOLO sampling mode (continuous / off) |
| `Y` | take a one-shot YOLO snapshot |
| `R` | remote YOLO (heavy `yolo11x`, drawn cyan) |
| `B` | YOLO input source |
| `M` | Sobel inference backend: GPU-copy ↔ readback |
| `O` | WGSL outline overlay on/off (Burn-independent compute lane) |
| `F` | align the main camera to the probe |
| `Click` | add a MobileSAM input point on the screen |
| `S` | segment from the current points (MobileSAM) |
| `X` | clear points + mask |

## Workspace

```
app/                 Bevy app: device sharing, interop backends, probe camera, YOLO/SAM plugins, HUD, WGSL compute lane
models/yolov11/      YOLOv11 ONNX → Burn detection crate (yolo11n / yolo11x)
models/mobilesam/    MobileSAM ONNX → Burn point-prompt segmentation crate
remote/              burn-remote compute server + clients (route heavy models off-device)
vendor/              patched burn-communication (raised websocket server frame limits)
docs/                see below
```

## Docs

- [`docs/GPU_COMPUTE_SHARING.md`](docs/GPU_COMPUTE_SHARING.md) — the why/how of the no-readback
  path: device sharing, the on-card handoff, the hardware reasoning, and the local-vs-remote split.
- [`docs/DEVICE_INTEROP.md`](docs/DEVICE_INTEROP.md) — the three frame-handoff approaches
  (readback vs GPU-copy vs true zero-copy) compared, with the CubeCL caveats.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — module map, the probe-camera pipeline, and
  plugin wiring.

## References

[Burn](https://burn.dev/) · [Bevy](https://bevyengine.org/) · [wgpu](https://wgpu.rs/)
