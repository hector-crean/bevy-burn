# TODO: Complete Device Sharing Implementation

This document tracks the remaining work to fully implement WebGPU device sharing between Bevy and Burn.

## Current Status

✅ **Completed:**
- Cargo workspace setup with latest versions (Bevy 0.18, Burn 0.21, wgpu 29.0)
- Basic Bevy application structure
- Burn tensor operations example
- Architecture documentation
- Example use cases

⚠️ **In Progress:**
- Device sharing implementation (using placeholder for now)

❌ **Not Started:**
- Full `WgpuDevice::Existing` integration
- Zero-copy texture/buffer sharing
- Neural network model loading
- Performance benchmarks

## High Priority Tasks

### 1. Implement `WgpuDevice::Existing` Integration

**File:** `app/src/device_sharing.rs`

```rust
// Current (placeholder):
pub fn create_shared_burn_device(...) -> WgpuDevice {
    WgpuDevice::default()  // Creates separate device
}

// Target implementation:
pub fn create_shared_burn_device(
    render_device: &RenderDevice,
    render_queue: &RenderQueue,
) -> WgpuDevice {
    let device = render_device.wgpu_device().clone();
    let queue = render_queue.wgpu_queue().clone();
    
    // Register Bevy's device with Burn's device registry
    let wgpu_setup = WgpuSetup::new(device, queue);
    let device_id = burn_wgpu::init_device(wgpu_setup);
    
    WgpuDevice::Existing(device_id)
}
```

**Challenges:**
- Need to understand Burn's internal device registry API
- May need to check Burn source code for `init_device` function
- Ensure proper Arc/Clone handling for device/queue

**Resources:**
- [burn-wgpu source](https://github.com/tracel-ai/burn/tree/main/crates/burn-wgpu)
- Burn Discord community

### 2. Zero-Copy Texture Sharing

**Goal:** Pass textures between Bevy and Burn without CPU round-trip

```rust
// Convert Bevy texture to Burn tensor (zero-copy)
fn texture_to_tensor(
    texture: &wgpu::Texture,
    device: &WgpuDevice,
) -> Tensor<Wgpu, 4> {
    // Map texture to Burn tensor without copying to CPU
    // Both should reference the same GPU memory
    todo!("Implement zero-copy texture wrapping")
}

// Convert Burn tensor to Bevy texture (zero-copy)
fn tensor_to_texture(
    tensor: Tensor<Wgpu, 4>,
) -> wgpu::Texture {
    // Extract underlying wgpu buffer from Burn tensor
    // Wrap as texture for Bevy
    todo!("Implement zero-copy tensor wrapping")
}
```

**Challenges:**
- Need access to Burn's internal buffer representations
- Ensure compatible texture formats and layouts
- Handle synchronization between Bevy render and Burn compute

### 3. Synchronization Between Bevy and Burn

**Goal:** Ensure correct ordering of operations

```rust
// Bevy renders to texture
bevy_render_pass.execute();

// Insert barrier/fence before Burn reads
ensure_render_complete();

// Burn processes texture
let processed = burn_model.forward(texture_tensor);

// Insert barrier/fence before Bevy reads result
ensure_compute_complete();

// Bevy displays result
bevy_display(processed);
```

**Implementation:**
- Use wgpu command buffer submission ordering
- Insert memory barriers where needed
- Consider async compute queues for parallelism

### 4. Example Neural Network Integration

Load and run a real neural network model:

```rust
// Load pre-trained model (e.g., from ONNX or Safetensors)
let model = StyleTransferNet::load(
    "models/style_transfer.mpk",
    &burn_device.device,
)?;

// Run inference
let output = model.forward(input_tensor);
```

**Steps:**
1. Choose a model type (style transfer, super-resolution, etc.)
2. Train or download pre-trained weights
3. Implement Burn model definition
4. Add model loading code
5. Integrate into Bevy update loop

## Medium Priority Tasks

### 5. Performance Benchmarking

Create benchmarks comparing:
- Separate devices vs shared device
- CPU transfer vs zero-copy approaches  
- Different model sizes and resolutions

**Metrics:**
- Frame time (ms)
- Memory usage (MB)
- GPU utilization (%)
- Bandwidth (GB/s)

### 6. Buffer Pool Management

Implement reusable buffer pool to avoid repeated allocations:

```rust
struct BufferPool {
    device: Arc<Device>,
    free_buffers: Vec<Buffer>,
    in_use_buffers: Vec<Buffer>,
}

impl BufferPool {
    fn acquire(&mut self, size: u64) -> Buffer { /* ... */ }
    fn release(&mut self, buffer: Buffer) { /* ... */ }
}
```

### 7. Error Handling

Add proper error handling for:
- Device initialization failures
- Model loading errors
- Out-of-memory conditions
- Synchronization issues

## Low Priority / Nice-to-Have

### 8. Multi-GPU Support

Support multiple GPUs:
- Let Bevy use one GPU
- Let Burn use another GPU
- Explicit data transfers between GPUs

### 9. Hot-Reload Models

Support reloading neural networks at runtime without restarting app.

### 10. Profiling Integration

Integrate with tools like:
- Tracy profiler
- Nsight Graphics
- RenderDoc

### 11. Example Gallery

Create multiple demo applications:
- Style transfer demo
- Super-resolution demo  
- Semantic segmentation demo
- Neural denoising demo

## Technical Debt

- [ ] Proper error types instead of `todo!()`
- [ ] Comprehensive documentation
- [ ] Unit tests for device sharing
- [ ] Integration tests
- [ ] CI/CD setup
- [ ] Cross-platform testing (Windows/Linux/macOS)

## Research Questions

1. **What is the exact API for `WgpuDevice::Existing`?**
   - Check Burn source code
   - Look for examples in Burn repo

2. **Can we share textures directly or only buffers?**
   - Investigate wgpu texture capabilities
   - Check if Burn supports texture tensors

3. **What are the performance implications?**
   - Does device sharing introduce overhead?
   - What's the optimal synchronization strategy?

4. **How to handle device loss/recovery?**
   - What happens if GPU resets?
   - Can we recover gracefully?

## Next Steps

**Immediate (this week):**
1. Research Burn's device registry API
2. Implement basic `WgpuDevice::Existing` usage
3. Test that both frameworks use same device

**Short-term (this month):**
1. Implement zero-copy buffer sharing
2. Add a simple neural network example
3. Create basic performance benchmarks

**Long-term (this quarter):**
1. Complete example gallery
2. Write comprehensive guide
3. Submit PR to Burn/Bevy for official examples

## Resources

- [Burn GitHub](https://github.com/tracel-ai/burn)
- [Bevy GitHub](https://github.com/bevyengine/bevy)
- [wgpu Documentation](https://docs.rs/wgpu/latest/wgpu/)
- [WebGPU Spec](https://www.w3.org/TR/webgpu/)

## Contributing

If you implement any of these features, please:
1. Update this TODO list
2. Add documentation
3. Include tests if applicable
4. Update EXAMPLES.md with usage patterns
