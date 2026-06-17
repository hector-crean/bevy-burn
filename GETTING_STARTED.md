# Getting Started

Quick start guide for the Bevy + Burn WebGPU integration.

## Prerequisites

### Required
- **Rust 1.87+** (latest stable recommended)
- **Windows 10/11** with DirectX 12 support, OR
- **Linux** with Vulkan support, OR  
- **macOS** with Metal support
- **GPU** with WebGPU support (most modern GPUs from 2016+)

### Windows-Specific
- **Visual Studio 2019/2022** with C++ build tools
- Windows SDK

### Linux-Specific  
- **Vulkan drivers** installed
- Development packages: `build-essential`, `pkg-config`

## Installation

### 1. Clone/Download the Project

```bash
git clone <your-repo-url> burnt
cd burnt
```

### 2. Verify Rust Installation

```bash
rustc --version
cargo --version
```

Should show Rust 1.87 or newer.

### 3. Build the Project

**Windows (Recommended):**

Open "x64 Native Tools Command Prompt for VS 2022" and run:
```cmd
cargo build --release
```

**Linux/macOS:**
```bash
cargo build --release
```

**Alternative (Windows with Git Bash):**
```cmd
build.bat
```

### 4. Run the Application

```bash
cargo run --release
```

You should see:
- A window with "Bevy + Burn WebGPU Integration" text
- Console logs showing Burn tensor operations
- FPS counter (if enabled)

## Project Structure

```
burnt/
├── Cargo.toml              # Workspace config
├── README.md               # Project overview
├── GETTING_STARTED.md      # This file
├── EXAMPLES.md             # Code examples
├── ARCHITECTURE.md         # Technical details
├── TODO.md                 # Implementation roadmap
├── build.bat               # Windows build script
└── app/
    ├── Cargo.toml          # App dependencies
    └── src/
        ├── main.rs                 # Entry point
        ├── device_sharing.rs       # WebGPU device utilities
        └── neural_rendering.rs     # Example ML pipeline
```

## Understanding the Code

### main.rs

The entry point sets up both Bevy and Burn:

```rust
fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_systems(Startup, (setup, initialize_burn_device).chain())
        .add_systems(Update, run_burn_compute)
        .run();
}
```

**Key systems:**
- `setup` - Creates Bevy camera and UI
- `initialize_burn_device` - Shares WebGPU device with Burn
- `run_burn_compute` - Runs ML operations each frame

### device_sharing.rs

Utilities for sharing the WebGPU device:

```rust
// Get Bevy's wgpu resources
let (device, queue) = get_bevy_wgpu_resources(&render_device, &render_queue);

// Create shared Burn device
let burn_device = create_shared_burn_device(&render_device, &render_queue);
```

### neural_rendering.rs

Example neural rendering pipeline (template for your own models).

## Making Your First Modification

### Example 1: Change the Tensor Operation

**File:** `app/src/main.rs`

Find the `run_burn_compute` function and modify the tensor operations:

```rust
fn run_burn_compute(burn_device: Option<Res<BurnDevice>>) {
    let Some(burn_device) = burn_device else { return };
    let device = &burn_device.device;

    // Change these values!
    let tensor_a = Tensor::<Wgpu, 2>::from_floats(
        [[1.0, 2.0], [3.0, 4.0]], 
        device
    );
    
    // Try different operations:
    let result = tensor_a + tensor_a;              // Addition
    let result = tensor_a * 2.0;                   // Scalar multiply
    let result = tensor_a.powf(2.0);              // Element-wise power
    let result = tensor_a.mean();                 // Reduction

    info!("Result: {:?}", result.to_data());
}
```

Rebuild and run to see the new result!

### Example 2: Add a Custom Bevy Component

Add ML-enhanced behavior to Bevy entities:

```rust
#[derive(Component)]
struct MLEnhanced {
    processing_enabled: bool,
}

fn process_ml_entities(
    query: Query<&MLEnhanced>,
    burn_device: Res<BurnDevice>,
) {
    for ml_component in &query {
        if ml_component.processing_enabled {
            // Run ML operations on this entity
            let input = create_input_tensor();
            let output = run_model(input, &burn_device.device);
            // Use output...
        }
    }
}
```

### Example 3: Load Your Own Neural Network

```rust
use burn::nn::Module;

#[derive(Module, Debug)]
struct MyModel<B: Backend> {
    // Define your model structure
    linear1: Linear<B>,
    linear2: Linear<B>,
}

impl<B: Backend> MyModel<B> {
    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.linear1.forward(x);
        let x = x.relu();
        self.linear2.forward(x)
    }
}

// In your initialization:
fn load_my_model(device: &WgpuDevice) -> MyModel<Wgpu> {
    let model = MyModel::load("path/to/weights.mpk", device)
        .expect("Failed to load model");
    model
}
```

## Common Issues

### Issue: "cannot open input file 'kernel32.lib'"

**Cause:** Wrong linker in PATH (Git Bash's `link` instead of MSVC's `link.exe`)

**Solution:** Use Visual Studio Developer Command Prompt or `build.bat`

### Issue: "WebGPU not supported"

**Cause:** GPU/drivers don't support WebGPU

**Solution:** 
1. Update GPU drivers
2. Check GPU compatibility
3. Try different backend: change `Backends::VULKAN | Backends::DX12` in main.rs

### Issue: High memory usage

**Cause:** Creating too many tensors or not reusing buffers

**Solution:**
1. Reuse tensors across frames
2. Implement buffer pooling
3. Profile with `cargo flamegraph`

### Issue: Low FPS

**Cause:** ML operations blocking render loop

**Solution:**
1. Reduce model size
2. Run ML at lower frequency (e.g., every 3rd frame)
3. Use async compute (advanced)

## Next Steps

### Beginner
1. ✅ Get the project running
2. ✅ Modify tensor operations
3. ✅ Read EXAMPLES.md for code patterns
4. Add your own Bevy systems
5. Experiment with different tensor shapes

### Intermediate
1. Implement zero-copy buffer sharing (see TODO.md)
2. Load a pre-trained model (ONNX, Safetensors)
3. Create a custom neural network
4. Profile performance improvements
5. Add UI controls for ML parameters

### Advanced
1. Implement `WgpuDevice::Existing` properly
2. Create multi-pass rendering + ML pipeline
3. Optimize for async compute
4. Contribute examples back to community
5. Research novel ML + graphics techniques

## Learning Resources

### Bevy
- [Bevy Book](https://bevyengine.org/learn/book/introduction/) - Official guide
- [Bevy Examples](https://bevyengine.org/examples/) - 100+ examples
- [Bevy Cheat Book](https://bevy-cheatbook.github.io/) - Quick reference

### Burn
- [Burn Book](https://burn.dev/book/) - Official documentation
- [Burn Examples](https://github.com/tracel-ai/burn/tree/main/examples) - Neural network examples
- [Burn API Docs](https://docs.rs/burn/) - API reference

### WebGPU
- [Learn wgpu](https://sotrh.github.io/learn-wgpu/) - Comprehensive tutorial
- [WebGPU Spec](https://www.w3.org/TR/webgpu/) - Official specification
- [wgpu Examples](https://github.com/gfx-rs/wgpu/tree/trunk/examples) - Low-level examples

### Machine Learning + Graphics
- [Neural Rendering](https://www.neuralrender.com/) - Research papers
- [Two Minute Papers](https://www.youtube.com/@TwoMinutePapers) - ML/graphics videos
- [Distill.pub](https://distill.pub/) - Visual ML explanations

## Getting Help

### Debugging Checklist
1. Check GPU drivers are up to date
2. Verify Rust version is 1.87+
3. Ensure Visual Studio build tools installed (Windows)
4. Try running in release mode (`--release`)
5. Check console for error messages
6. Enable Bevy logging: `RUST_LOG=debug cargo run`

### Community Resources
- [Bevy Discord](https://discord.gg/bevy) - Very active community
- [Burn Discord](https://discord.gg/uPEBbYYDB6) - ML framework help
- [wgpu Matrix](https://matrix.to/#/#wgpu:matrix.org) - WebGPU questions
- [r/rust](https://reddit.com/r/rust) - General Rust help

### Reporting Issues
When reporting issues, include:
1. Operating system and version
2. GPU model and driver version
3. Rust version (`rustc --version`)
4. Full error message
5. Minimal reproduction code

## Contributing

Contributions welcome! Areas that need work:

1. **Documentation** - Improve guides and examples
2. **Testing** - Add unit and integration tests  
3. **Examples** - Create demo applications
4. **Performance** - Optimize device sharing
5. **Cross-platform** - Test on Linux/macOS

See TODO.md for detailed task list.

## License

[Your license here - MIT, Apache 2.0, etc.]

## Acknowledgments

- **Bevy** - Amazing game engine
- **Burn** - Powerful ML framework
- **wgpu** - Excellent WebGPU implementation
- The Rust community for excellent tools and support
