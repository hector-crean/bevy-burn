# Bevy ↔ Burn texture interop: getting a rendered frame into a tensor

> For the conceptual overview (why share a device, the hardware reasoning, the
> GPU-resident vs true-zero-copy distinction, the local-vs-remote split), see
> [`GPU_COMPUTE_SHARING.md`](GPU_COMPUTE_SHARING.md). This document is the
> nuts-and-bolts comparison of the three frame-handoff approaches.

This document compares the ways to move a frame that **Bevy rendered on the GPU**
into a **Burn tensor** for inference, given that both frameworks now share a
single `wgpu` device (see `app/src/device_sharing.rs` and `ARCHITECTURE.md`).

There are three approaches. Only one is fully implemented today (readback); a
second (GPU-copy) has had its key feasibility blocker validated empirically; the
third (true zero-copy) is not possible with the current public APIs.

| Approach | CPU round-trip? | Status | Public API only? | Effort to finish |
|---|---|---|---|---|
| **A. GPU readback** | Yes (GPU→CPU→GPU) | ✅ implemented (`readback.rs`, secondary) | Yes | done |
| **B. GPU-copy** (`copy_texture_to_buffer` → Burn buffer) | No (stays on GPU) | ✅ implemented (`gpu_copy.rs`, **primary/default**) | Yes (with caveats) | done |
| **C. True zero-copy** (wrap Bevy's texture as a tensor) | No | ❌ not feasible | No — needs a CubeCL fork | n/a |

Both A and B are live as **swappable plugins** (`GpuCopyPlugin`, `ReadbackInferencePlugin`),
selected by the `InferenceMethod` resource and toggled at runtime with the **`M`** key.
GPU-copy is the default; readback's reader entity is only spawned while it's selected,
so the secondary path costs nothing when inactive. Both feed the same Sobel CNN and were
verified to produce identical edge intensity (`0.0054`) on the same frame.

---

## A. GPU readback (implemented)

**What runs today.** The probe camera renders to a `Handle<Image>`; Bevy's built-in
`Readback::texture(handle)` copies the texture to a CPU-mappable buffer and fires
`ReadbackComplete` with the raw bytes; the observer `on_probe_readback`
(`app/src/probe_scene.rs`) uploads those bytes into a Burn tensor on the shared
device and runs inference.

```
Bevy render → texture (VRAM)
            → [GPU copy_texture_to_buffer] → mappable buffer (VRAM)
            → [map_async]                  → CPU bytes (Vec<u8>)
            → [Burn from_floats]           → tensor (VRAM, shared device)
```

**Pros**
- Simple, robust, uses only stable public Bevy + Burn APIs.
- Format-agnostic: works with the `Rgba8UnormSrgb` render target as-is.
- No knowledge of CubeCL internals.

**Cons**
- Full **GPU→CPU→GPU round-trip** every frame. For 512² RGBA8 that's 1 MB down
  and ~1 MB back per frame, plus map latency (typically a frame or two behind).
- The data leaves the GPU even though producer (Bevy) and consumer (Burn) are on
  the *same* device — wasteful precisely because the device is shared.

**When it's the right choice.** Low frame rates, small textures, or when you also
need the pixels on the CPU anyway. It's the correct default until the GPU-copy
path is wired.

---

## B. GPU-copy: `copy_texture_to_buffer` into a Burn-owned buffer (recommended next)

**Idea.** Skip the CPU. Allocate a Burn tensor on the shared device, get the
`wgpu::Buffer` that backs it, and issue a GPU-side `copy_texture_to_buffer` from
Bevy's render-target texture straight into that buffer. Producer and consumer
share the device, so nothing crosses the PCIe/CPU boundary.

```
Bevy render → texture (VRAM)
            → [GPU copy_texture_to_buffer] → Burn tensor's buffer (VRAM, shared device)
            → tensor used directly by the model
```

### What we validated (`app/src/zero_copy.rs`)

The linchpin question was: *can app code reach the `wgpu::Buffer` behind a Burn
tensor on the shared device, and does it allow being a copy destination?* Yes —
proven at runtime:

```
🧪 reached Burn tensor's wgpu::Buffer on shared device —
   buffer=16777216 bytes, usage=BufferUsages(COPY_SRC | COPY_DST | STORAGE | INDIRECT), COPY_DST=true
   tensor occupies offset=0 size=64 within that buffer
```

The reachability chain (all public API):

```rust
// NOTE: must use the *un-fused* backend — see caveat 1.
let t = Tensor::<CubeBackend<WgpuRuntime, f32, i32, u32>, 1>::zeros([n], &device);
let cube = t.into_primitive().tensor();              // CubeTensor<WgpuRuntime>
let res  = cube.client.get_resource(cube.handle.clone()).unwrap();
let wgpu_res = res.resource();                        // &WgpuResource
let buffer: &wgpu::Buffer = &wgpu_res.buffer;         // wgpu 29 — same crate as Bevy
// wgpu_res.offset / wgpu_res.size delimit this tensor's slice of the buffer
```

CubeCL allocates its tensor buffers with `STORAGE | COPY_SRC | COPY_DST`
(`cubecl-wgpu .../compute/mem_manager.rs`), so the buffer is a **legal copy
destination** — the requirement for `copy_texture_to_buffer`.

### Caveats to handle in a real implementation

1. **The `fusion` feature hides the buffer.** `burn_wgpu::Wgpu` with our
   `features = ["fusion"]` is `Fusion<CubeBackend<..>>`; its tensors are lazy
   `FusionTensor`s with no concrete handle. Interop tensors must use the
   underlying `CubeBackend<WgpuRuntime, f32, i32, u32>` directly (it resolves to
   the same shared device/client). Either run the model on the un-fused backend,
   or copy into an un-fused tensor and hand it to the fused graph.

2. **Sub-allocation: respect offset/size.** A 64-byte tensor sits inside a 16 MB
   page. The copy's buffer offset must be `wgpu_res.offset`, and you must not
   assume offset 0 or that the buffer size equals the tensor size.

3. **Texture format.** CubeCL tensors are **buffer-backed, not texture-backed**,
   and `copy_texture_to_buffer` copies raw bytes. If the render target is
   `Rgba8UnormSrgb` (1 byte/channel), the buffer receives `u8` bytes that then
   need a GPU conversion kernel to become `f32`. **Simplest fix:** make the probe
   render target `Rgba32Float` so the copied bytes are already `f32` RGBA and map
   directly onto an `f32` tensor (then `permute` `[H,W,4] → [1,4,H,W]`). Row
   pitch stays 256-aligned for our sizes (512×16 = 8192).

4. **Where the copy must run.** The source `wgpu::Texture` lives in the **render
   world** (`RenderAssets<GpuImage>`), not the main world. So the copy belongs in
   a render-graph node or a render-world system, which also has `RenderDevice` /
   `RenderQueue`. The Burn buffer handle (or the whole tensor) must be passed into
   the render world (e.g. via an extracted resource).

5. **Synchronization.** The copy is submitted on the shared queue; ensure the
   Burn read happens after it (queue ordering on one device, or `client.sync()`).

### Implementation (`app/src/gpu_copy.rs`)

`GpuCopyPlugin` wires it up:
- **main world setup** allocates an un-fused `CubeBackend` `Int` tensor (`[H*W]`,
  one `i32` per pixel), extracts its `(wgpu::Buffer, offset)`, and publishes a
  `GpuCopyConfig` (extracted into the render world via `ExtractResourcePlugin`).
- **render world** (`record_gpu_copy`, in `RenderSystems::Cleanup`, i.e. after the
  render graph) looks up the probe `GpuImage` and records
  `copy_texture_to_buffer(texture → Burn buffer @ offset)` on the shared
  `RenderQueue`.
- **main world inference** (`run_gpu_copy_inference`) unpacks the packed RGBA8
  texels to grayscale **on the GPU** (`bitwise_and_scalar` / `bitwise_right_shift_scalar`),
  runs the Sobel CNN, and writes `InferenceResults`.

Each caveat above is handled: un-fused backend (1), `wgpu_res.offset` honored (2),
`Rgba8UnormSrgb` kept with a GPU bit-unpack instead of a float target (3), copy in
the render world where the texture lives (4), shared single queue orders the copy
before Burn's reads (5).

**Verified:** GPU-copy and readback produce identical edge intensity (`0.0054`) on
the same frame — proof the no-CPU path delivers the same pixels.

**Pros:** no CPU round-trip; uses the shared device as intended; public APIs.
**Cons:** render-graph plumbing; couples to a few CubeCL types (`CubeTensor`,
`WgpuResource`) that are public but lower-level; the texture→buffer copy still runs
while readback is the active backend (negligible — a 1 MB GPU copy).

---

## C. True zero-copy: wrap Bevy's texture/buffer as a tensor (not feasible)

**Idea.** No copy at all — register Bevy's existing GPU allocation with Burn so a
tensor *is* the render target's memory.

**Why it doesn't work (today).** CubeCL's `WgpuStorage` maps opaque `StorageId`s
to `wgpu::Buffer`s in a **private** `HashMap`, and the only allocation path
(`WgpuStorage::alloc`) always calls `device.create_buffer` — it creates new
buffers. There is:

- no public method to *register* an externally-created `wgpu::Buffer` and get
  back a `Handle`/`StorageId`;
- no way to construct a `ManagedMemoryHandle` from user code (the type is not
  publicly constructible);
- and tensors are buffer-backed anyway, so a *texture* could never be wrapped
  without a copy regardless.

Achieving this would require **forking CubeCL** to add e.g.
`WgpuStorage::register_external_buffer(buffer) -> StorageId` plus a
`ComputeClient::tensor_from_buffer(..)`, or unsafe handle forging (fragile and
unsound). Not worth it for this project; the GPU-copy path captures essentially
all the benefit.

---

## Recommendation

1. **Default to GPU-copy (B)** — it's the primary path and removes the per-frame
   CPU round-trip while staying on public APIs.
2. **Keep readback (A)** as the secondary/fallback backend — simpler, format-agnostic,
   and useful for A/B verification. Toggle with `M`.
3. **Skip true zero-copy (C)** unless you're willing to maintain a CubeCL fork.

The `zero_copy.rs` module is an experiment/proof, not production code — it logs
the buffer facts once at startup and otherwise does nothing.
