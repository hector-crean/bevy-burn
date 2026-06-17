# Examples and Use Cases

This document shows practical examples of using the Bevy + Burn WebGPU integration.

## Example 1: Simple Tensor Operations

```rust
use burn::tensor::Tensor;
use burn_wgpu::Wgpu;
use bevy::prelude::*;

fn gpu_compute_system(burn_device: Res<BurnDevice>) {
    let device = &burn_device.device;
    
    // Create tensors on the GPU
    let a = Tensor::<Wgpu, 2>::from_floats([[1.0, 2.0], [3.0, 4.0]], device);
    let b = Tensor::<Wgpu, 2>::from_floats([[5.0, 6.0], [7.0, 8.0]], device);
    
    // GPU matrix multiplication
    let result = a.matmul(b);
    
    // Sync and print result
    println!("Result: {:?}", result.to_data());
}
```

## Example 2: Image Processing Pipeline

```rust
use burn::tensor::Tensor;
use burn_wgpu::Wgpu;

fn process_frame(
    texture_data: &[u8],  // From Bevy renderer
    width: usize,
    height: usize,
    device: &WgpuDevice,
) -> Vec<u8> {
    // Reshape to [1, 3, height, width] for Burn
    let shape = [1, 3, height, width];
    let tensor = Tensor::<Wgpu, 4>::from_data(
        texture_data.into(),
        device,
    ).reshape(shape);
    
    // Process with neural network or image filters
    let processed = apply_filter(tensor);
    
    // Convert back to image format
    processed.into_data().into_vec()
}

fn apply_filter(input: Tensor<Wgpu, 4>) -> Tensor<Wgpu, 4> {
    // Example: Simple brightness/contrast adjustment
    let brightness = 1.2;
    let contrast = 1.1;
    
    input * brightness * contrast
}
```

## Example 3: Real-time Style Transfer

```rust
use burn::nn::Module;
use burn::tensor::Tensor;
use burn_wgpu::Wgpu;

// Define a simple style transfer model
#[derive(Module, Debug)]
struct StyleTransferNet<B: Backend> {
    encoder: ConvBlock<B>,
    residual: ResidualBlock<B>,
    decoder: ConvBlock<B>,
}

impl<B: Backend> StyleTransferNet<B> {
    pub fn forward(&self, input: Tensor<B, 4>) -> Tensor<B, 4> {
        let features = self.encoder.forward(input);
        let transformed = self.residual.forward(features);
        self.decoder.forward(transformed)
    }
}

// Bevy system to apply style transfer
fn style_transfer_system(
    burn_device: Res<BurnDevice>,
    mut images: ResMut<ProcessedImages>,
    camera: Query<&Camera>,
) {
    // Get rendered frame from Bevy
    let frame_texture = camera.get_render_target();
    
    // Convert to Burn tensor (zero-copy with shared device)
    let input_tensor = texture_to_tensor(frame_texture, &burn_device.device);
    
    // Run style transfer model
    let model = load_style_model(&burn_device.device);
    let output_tensor = model.forward(input_tensor);
    
    // Convert back to texture
    let styled_texture = tensor_to_texture(output_tensor);
    
    images.styled_frame = Some(styled_texture);
}
```

## Example 4: Neural Upsampling (DLSS-like)

```rust
// Render at lower resolution, upscale with neural network

fn neural_upscale_system(
    render_device: Res<RenderDevice>,
    burn_device: Res<BurnDevice>,
) {
    // Render at 720p
    let low_res_texture = render_scene_at_resolution(1280, 720);
    
    // Upscale to 4K with neural network
    let upscaled = neural_upscale(
        low_res_texture,
        3840,
        2160,
        &burn_device.device,
    );
    
    // Display at 4K
    present_frame(upscaled);
}

fn neural_upscale(
    input: Texture,
    target_width: usize,
    target_height: usize,
    device: &WgpuDevice,
) -> Texture {
    // Convert texture to tensor
    let input_tensor = texture_to_tensor(input, device);
    
    // Load super-resolution model
    let model = load_esrgan_model(device);
    
    // Upscale
    let upscaled_tensor = model.forward(input_tensor);
    
    // Convert back to texture
    tensor_to_texture(upscaled_tensor)
}
```

## Example 5: Zero-Copy Buffer Sharing

The key advantage of shared device is zero-copy operations:

```rust
use wgpu::Buffer;

fn share_buffer_example(
    render_device: Res<RenderDevice>,
    burn_device: Res<BurnDevice>,
) {
    // Create a buffer in Bevy's renderer
    let bevy_buffer = render_device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shared_buffer"),
        size: 1024 * 1024,
        usage: wgpu::BufferUsages::STORAGE 
            | wgpu::BufferUsages::COPY_SRC 
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    
    // Bevy writes to buffer during rendering
    write_bevy_data(&bevy_buffer);
    
    // Burn reads from same buffer (zero-copy!)
    // Both access the same GPU memory
    let tensor = tensor_from_buffer(&bevy_buffer, &burn_device.device);
    
    // Process with Burn
    let result = process_tensor(tensor);
    
    // Write result back to same buffer
    write_tensor_to_buffer(result, &bevy_buffer);
    
    // Bevy reads result (zero-copy!)
    use_in_bevy_shader(&bevy_buffer);
}
```

## Performance Tips

1. **Minimize CPU<->GPU transfers**: Keep data on GPU as long as possible
2. **Batch operations**: Group multiple Burn operations together
3. **Async compute**: Use Burn compute while Bevy is rendering
4. **Pre-warm models**: Load neural networks during startup
5. **Use half-precision**: F16 tensors for faster inference (when accuracy allows)

## Common Patterns

### Pattern 1: Render → Process → Display
```
Bevy Render → Burn Process → Bevy Display
```

### Pattern 2: Async Compute
```
Frame N: Bevy Render
      ↓
Frame N: Burn Process (async)
      ↓
Frame N+1: Bevy Display result
```

### Pattern 3: Dual Pipeline
```
Graphics Pipeline (Bevy): 60 FPS
Compute Pipeline (Burn): 30 FPS (heavier ML)
Composite results in Bevy
```

## Further Reading

- [Burn Book](https://burn.dev/book/) - Official Burn documentation
- [Bevy Examples](https://bevyengine.org/examples/) - Bevy engine examples
- [wgpu Tutorial](https://sotrh.github.io/learn-wgpu/) - Understanding WebGPU
- [Neural Rendering](https://www.neuralrender.com/) - ML + Graphics techniques
