# GPU Compute on a Shared WebGPU Device (render → ML inference)

> How this codebase runs **machine-learning inference (Burn)** on frames that
> **Bevy rendered (wgpu)** without ever moving the pixels off the GPU — by making
> both frameworks share *one* wgpu device and VRAM pool. A reference guide, not a
> design decision. For the detailed approach comparison (readback vs GPU-copy vs
> true zero-copy) see [`DEVICE_INTEROP.md`](DEVICE_INTEROP.md).

## TL;DR

Bevy renders a "probe camera" to a texture; Burn runs a model on that frame. The
naive way is to read the texture back to the CPU and re-upload it as model input —
a full GPU→CPU→GPU round-trip every frame. Instead, we make **Bevy and Burn share
the same `wgpu::Device`**, so the rendered texture and the model's input tensor
live in the *same VRAM pool*. The frame is handed to the model with a single
**on-card `copy_texture_to_buffer`** — no CPU involvement, no PCIe transfer, no
pipeline stall. The model then computes on the shared device. The pixels never
leave the GPU.

Two things make this work and they are separate ideas:

1. **Device sharing** — one wgpu device for *both* the renderer and the compute
   engine, so allocations are mutually addressable (the foundation).
2. **GPU-resident handoff** — a same-device texture→buffer copy instead of a CPU
   round-trip (the per-frame win).

## The two paths

The naive ("readback") path routes the frame through the CPU even though producer
and consumer are the same GPU:

```
Bevy render ─► texture (VRAM) ─► copy to mappable buffer ─► map_async to system RAM
                                                            ─► re-upload to VRAM ─► Burn reads
              └──────────── crosses the CPU/PCIe boundary twice ─────────────┘
                           + CPU waits for the GPU (stall) + ≥1 frame of latency
```

The GPU-resident path keeps everything on-card:

```
Bevy render ─► texture (VRAM) ─► [same-device copy_texture_to_buffer] ─► Burn tensor's buffer (VRAM)
                                 (one queue, submissions ordered, no CPU involvement)
```

Producer (Bevy) and consumer (Burn) are the *same device and queue*, so the copy
and the model's reads are just ordered commands on one timeline — the CPU never
blocks, and nothing crosses the bus.

## The enabling mechanism

### (1) One device, shared

Burn's wgpu backend (`burn-wgpu` → `cubecl-wgpu`) and Bevy (`bevy_render`) resolve
to the **same `wgpu` crate version** in this workspace (29.x — see the workspace
`Cargo.toml` and [`DEVICE_INTEROP.md`](DEVICE_INTEROP.md)). That means a
`wgpu::Device` created by Bevy is the *exact same Rust type* Burn expects, so we
can hand Bevy's live device/queue/adapter/instance straight to Burn instead of
letting Burn create its own:

```rust
// app/src/device_sharing.rs:81-92 — read Bevy's handles from the render sub-app,
// build a WgpuSetup, and register it with Burn/CubeCL.
WgpuSetup {
    instance: (**render_instance.0).clone(),
    adapter:  (**render_adapter.0).clone(),
    device:   render_device.wgpu_device().clone(),
    queue:    (**render_queue.0).clone(),
    backend:  adapter_info.0.backend,
};
let burn_device = init_device(setup, Default::default());
```

After this, any `Tensor::<Wgpu, _>::…(&burn_device)` allocates in the **same VRAM
pool Bevy renders into**. One GPU context, one queue, one memory pool. This is the
"resource sharing" — the genuine shared substrate that the per-frame trick relies
on.

> Why a plugin `finish` + the render sub-app: Bevy only keeps `RenderInstance` in
> the render world, and the device isn't created until `RenderPlugin::finish`. So
> `BurnSharingPlugin` does its work in `Plugin::finish`, reading from
> `app.get_sub_app(RenderApp)`. (`device_sharing.rs:45-96`.)

### (2) Combined usage flags — the same idea as compute→render

A GPU allocation can only be bound for the uses it was *created* to allow. The
texture→buffer copy is legal only because **both endpoints carry the right usage**:

- **Source texture** (the probe render target) — needs `COPY_SRC` on top of its
  render-attachment / `TEXTURE_BINDING` usage.
- **Destination buffer** (the one backing the Burn tensor) — CubeCL allocates all
  tensor buffers with `STORAGE | COPY_SRC | COPY_DST`, so the buffer is already a
  legal **copy destination** *and* directly readable by compute kernels. We
  verified this at runtime (`zero_copy.rs`):
  `usage=BufferUsages(COPY_SRC | COPY_DST | STORAGE | INDIRECT), COPY_DST=true`.

Because the destination already allows `STORAGE`, the *same* buffer the copy wrote
is then read directly by Burn's compute kernels — no second staging step.

## Where this happens in the repo

### (a) Probe frame → Burn tensor, no CPU round-trip (`gpu_copy.rs`)

The destination tensor is allocated once on the shared device, and we reach the
`wgpu::Buffer` (plus its sub-allocation offset) behind it:

```rust
// app/src/gpu_copy.rs:94-103
let packed = Tensor::<WgpuRaw, 1, Int>::zeros([w * h], &burn_device.device);
let cube = packed.clone().into_primitive();          // Int primitive IS the CubeTensor
let resource = cube.client.get_resource(cube.handle.clone()).unwrap();
let wr = resource.resource();                         // &WgpuResource → wr.buffer, wr.offset
```

Each frame a **render-world** system records the copy on the shared queue — after
the render graph, so the probe texture is fully drawn:

```rust
// app/src/gpu_copy.rs:141-157 (in RenderSystems::Cleanup)
encoder.copy_texture_to_buffer(
    gpu_image.texture.as_image_copy(),
    wgpu::TexelCopyBufferInfo {
        buffer: &config.buffer,
        layout: wgpu::TexelCopyBufferLayout {
            offset: config.offset,               // honor CubeCL sub-allocation
            bytes_per_row: Some(config.bytes_per_row),
            rows_per_image: Some(config.height),
        },
    },
    wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
);
render_queue.0.submit([encoder.finish()]);
```

### (b) Compute on the shared tensor — entirely GPU-side

The copied buffer holds packed `Rgba8UnormSrgb` texels (one `i32` per pixel). We
keep the render format as-is and **unpack + convert on the GPU** with Burn bitwise
ops — no CPU touches the pixels:

```rust
// app/src/gpu_copy.rs:183-205 — unpack little-endian RGBA8 → grayscale on the GPU
let r = packed.clone().bitwise_and_scalar(0xFF).float();
let g = packed.clone().bitwise_right_shift_scalar(8).bitwise_and_scalar(0xFF).float();
let b = packed.clone().bitwise_right_shift_scalar(16).bitwise_and_scalar(0xFF).float();
let gray = r.mul_scalar(0.299/255.0).add(g.mul_scalar(0.587/255.0)).add(b.mul_scalar(0.114/255.0));
let edge = model.edge_intensity(gray.reshape([1, 1, h, w]));   // Sobel CNN, neural_rendering.rs
```

### (c) GPU-resident YOLO (`yolo.rs`)

The light YOLOv11-nano detector consumes the *same* `GpuCopyTensor` directly: it
unpacks the packed RGBA to `[1,3,H,W]` on the GPU and calls `model.forward` on the
shared device — no readback in the whole detect path. (`yolo.rs`,
`gpu_resident_snapshot`.) This is the payoff: the GPU-copy investment feeds a real
model end-to-end with zero CPU round-trips.

## Why it's so much faster

Each win maps to a hardware reality:

1. **No PCIe transfer.** Readback *and* re-upload both cross the CPU↔GPU bus.
   PCIe bandwidth (~16–32 GB/s) is an order of magnitude below on-card VRAM
   bandwidth (hundreds of GB/s to TB/s). A 640² RGBA frame is ~1.6 MB *each way,
   per frame* — entirely avoided.
2. **No pipeline stall / sync point.** A readback forces the CPU to *wait* for the
   GPU to finish and the copy to land — a synchronization barrier that drains the
   GPU's async pipeline and serializes CPU and GPU. The shared-device copy stays
   asynchronous: the texture→buffer copy and the model's reads are ordered commands
   on one queue. The CPU never blocks.
3. **No latency penalty.** A round-trip renders data at least one frame stale (read
   back frame N, upload, infer on N+1). The GPU-resident path infers on this
   frame's pixels this frame.
4. **No redundant memory.** One shared VRAM pool serves both the render target and
   the tensor instead of a VRAM copy *plus* a RAM copy *plus* a re-upload.

## Honest nuance: "GPU-resident" vs "true zero-copy"

There is still **one on-card copy** here (`copy_texture_to_buffer`). It is *not*
literally zero-copy in the compute→render sense, where the same allocation is bound
as both a compute-write and a render-read with only a memory barrier between. The
reason: CubeCL tensors are **buffer-backed**, the render target is a **texture**,
and CubeCL exposes **no public way to register an externally-created `wgpu::Buffer`
(or texture) as a tensor** — its storage map and handle types are private. Wrapping
Bevy's texture as a tensor with no copy would require **forking CubeCL**. See
[`DEVICE_INTEROP.md` §C](DEVICE_INTEROP.md) for the full analysis.

The practical point: the expensive thing — the **CPU round-trip and the stall it
forces** — is gone. A single same-device texture→buffer copy is cheap (on-card VRAM
bandwidth, fully async) and captures essentially all the benefit. So we say
**"GPU-resident, no CPU round-trip"** rather than "zero-copy".

## The return trip: rendering inference output without a round-trip (compute → render)

Everything above is the *input* direction (rendered frame → tensor). The *output*
direction — **drawing the model's result** — matters just as much, and today most
of it still round-trips through the CPU:

- **SAM mask** (`app/src/sam.rs`): the mask tensor is pulled to the CPU
  (`postprocess` → `into_data().to_vec()`), packed into a `Vec<u8>`, written to an
  `Image` (`img.data = Some(buf)`), and then **re-uploaded by Bevy** to a texture
  the overlay material samples. That's a full GPU→CPU→GPU round-trip on the output —
  the very thing we avoid on the input.
- **YOLO boxes**: `Vec<Detection>` on the CPU → gizmo line strips. Boxes are tiny,
  so the round-trip is irrelevant here — keep it simple.

For **dense outputs** (segmentation masks, depth/heatmaps, anything per-pixel) the
round-trip is worth closing. And here is the useful asymmetry:

> **Output-side zero-copy is feasible without a CubeCL fork — unlike the input
> side.** Wrapping Bevy's texture *as a Burn tensor* failed because CubeCL won't
> let you register an *external* buffer (§ above). The output direction is the
> reverse: the data already lives in a **Burn-owned `wgpu::Buffer`** we can reach
> with the same public chain used in `gpu_copy.rs`
> (`cube.client.get_resource(handle).resource().buffer`), and that buffer is
> created `STORAGE | COPY_SRC | COPY_DST`. So we just feed *Burn's* buffer into
> *Bevy's* render pipeline — no foreign registration required.

Two ways to do it, mirroring the input options:

### Option A — true zero-copy: bind the tensor's buffer as a render storage buffer

The mask buffer already has `STORAGE` usage, so a **custom Bevy material / render
pipeline** can bind that *same allocation* (read-only) and have the fragment
shader index it by pixel — exactly the compute→render pattern from the reference
LBM/flow doc, where the compute output *is* the render input with only a memory
barrier between. No copy at all.

```wgsl
// sketch: overlay fragment shader reads the mask straight from the Burn buffer
@group(2) @binding(0) var<storage, read> mask: array<u32>;   // the tensor's wgpu::Buffer
// frag: let v = mask[pixel_y * width + pixel_x]; if v > 0 { return overlay_color; }
```

Caveats: bind at the tensor's sub-allocation `offset` (CubeCL pages); the buffer is
raw typed data, not a sampleable texture, so the shader indexes a storage array
rather than `textureSample`; and the material lives in a custom pipeline (more
plumbing than `StandardMaterial`).

### Option B — GPU-resident copy: `copy_buffer_to_texture` into a Bevy texture

The exact inverse of the input path. In a render-world system, copy the Burn mask
buffer into the `GpuImage` texture backing the overlay `Image` — then a stock
`StandardMaterial` samples it as usual. One on-card copy, **no CPU round-trip**,
and it reuses the existing texture-sampling overlay (minimal new code). The buffer
layout must match the texture format (e.g. emit the mask as `Rgba8`/`R8`).

This is the same trade as the input side: **Option B (one same-device copy) is the
pragmatic "GPU-resident" choice; Option A is literal zero-copy but needs a custom
render pipeline.** Either eliminates the CPU round-trip that the current SAM mask
path pays.

## The other axis: when compute *can't* share the GPU (`remote/`)

Device sharing only helps when the compute runs on the *same machine's* GPU. For
**heavy models** we route inference to a separate compute server over the network
via `burn-remote`: `RemoteBackend` is a normal Burn backend whose tensor ops
serialize over a websocket to a server that owns the real device. This is the
**opposite extreme** of GPU-resident sharing — the frame is necessarily read back
to the CPU and shipped over the wire — and that trade is correct for a big model
that wouldn't fit the local budget or that you want off the render loop.

The deliberate split:

| Model weight | Path | Frame handling |
|---|---|---|
| Light (e.g. yolo11n, Sobel) | local, **shared wgpu device** | GPU-resident, no CPU round-trip |
| Heavy (e.g. yolo11x) | remote, `burn-remote` | CPU readback + network serialization |

See the `remote/` crate (`server`, `yolo_client`) and `app/src/yolo.rs`
(`trigger_remote_yolo`, the `R` key).

## When you *do* still need a readback

Keep data GPU-resident **unless the CPU is the genuine consumer**. A round-trip is
correct when:

- the pixels (or results) must actually reach the CPU — e.g. saving a frame,
  CPU-side post-processing, or feeding a remote backend;
- you want a simple, format-agnostic, public-API-only path for A/B verification.

The `ReadbackInferencePlugin` (`app/src/readback.rs`) is exactly this: Bevy's
`Readback::texture` → `ReadbackComplete` → CPU bytes → tensor. It's a swappable
backend (toggle with `M`) and was verified to produce **identical** results to the
GPU-copy path (edge intensity `0.0054` on the same frame) — proof the no-CPU path
delivers the same pixels. Do readbacks **asynchronously** (observer-based, as Bevy
does) so they never stall the frame.

## Checklist for adding a new shared-GPU compute path

1. **Share the device once.** Register Bevy's wgpu device/queue/adapter/instance
   with Burn in `Plugin::finish` (`device_sharing.rs`). All interop tensors must be
   created with the resulting `BurnDevice`, not `Default` (which would make a *new*
   device and defeat sharing).
2. **Use the un-fused backend for interop tensors.** `burn_wgpu::Wgpu` with the
   `fusion` feature is `Fusion<CubeBackend<..>>`, whose lazy tensors have no
   concrete handle. Reach the buffer via `CubeBackend<WgpuRuntime, f32, i32, u32>`
   (`WgpuRaw` in `gpu_copy.rs`).
3. **Give both endpoints the right usage flags.** The source texture needs
   `COPY_SRC`; CubeCL buffers already carry `STORAGE | COPY_SRC | COPY_DST`.
4. **Respect sub-allocation.** A small tensor sits at some `offset` inside a larger
   CubeCL memory page — use `wr.offset`, never assume 0.
5. **Record the copy where the texture lives.** The source `GpuImage` is in the
   **render world**; record `copy_texture_to_buffer` in a render-world system (after
   the render graph, e.g. `RenderSystems::Cleanup`). Pass the Burn buffer handle in
   via an extracted resource.
6. **Let queue order do the syncing.** One shared queue orders the copy before the
   model's reads — don't add manual fences; `client.sync()` only where you must
   read on the CPU.
7. **Reach for `Readback` only when the CPU is the actual consumer**, and do it
   asynchronously.
8. **For dense *output* (masks, depth, heatmaps), don't round-trip either.** The
   result already lives in a Burn-owned buffer — render it via a storage-buffer
   material (Option A, true zero-copy) or `copy_buffer_to_texture` into a Bevy
   texture (Option B, one same-device copy). Only `into_data()` it when the CPU is
   the genuine consumer. (See "The return trip" above.)
