// Burn-independent WGSL compute lane: Sobel edge / outline detection on the probe
// camera's render target, written into a storage texture the render pipeline
// samples directly (a UI panel) — no Burn, no CubeCL, no CPU round-trip.
//
// The Sobel X/Y kernels mirror the Burn `Conv2d` in `app/src/neural_rendering.rs`,
// so the two lanes (hand-written WGSL vs Burn) are directly comparable.

// Probe frame: a sampled (non-storage) texture — `textureLoad` needs only
// TEXTURE_BINDING, which the probe render target already has.
@group(0) @binding(0) var src: texture_2d<f32>;
// Output: a storage-writable texture (Rgba8Unorm — storage textures can't be srgb).
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;

struct OutlineParams {
    width: u32,
    height: u32,
    threshold: f32,
    _pad: f32,
}
@group(0) @binding(2) var<uniform> params: OutlineParams;

// Rec. 601 luminance of the texel at `p`, clamped to the image bounds.
fn luma_at(p: vec2<i32>) -> f32 {
    let hi = vec2<i32>(i32(params.width) - 1, i32(params.height) - 1);
    let c = clamp(p, vec2<i32>(0, 0), hi);
    let rgb = textureLoad(src, c, 0).rgb;
    return dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
}

@compute @workgroup_size(8, 8)
fn outline_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let p = vec2<i32>(i32(gid.x), i32(gid.y));

    // 3x3 luminance neighbourhood.
    let tl = luma_at(p + vec2<i32>(-1, -1));
    let tc = luma_at(p + vec2<i32>( 0, -1));
    let tr = luma_at(p + vec2<i32>( 1, -1));
    let ml = luma_at(p + vec2<i32>(-1,  0));
    let mr = luma_at(p + vec2<i32>( 1,  0));
    let bl = luma_at(p + vec2<i32>(-1,  1));
    let bc = luma_at(p + vec2<i32>( 0,  1));
    let br = luma_at(p + vec2<i32>( 1,  1));

    // Sobel X (vertical edges) and Sobel Y (horizontal edges) — same kernels as
    // the Burn conv2d reference.
    let gx = (-1.0 * tl) + (1.0 * tr)
           + (-2.0 * ml) + (2.0 * mr)
           + (-1.0 * bl) + (1.0 * br);
    let gy = (-1.0 * tl) + (-2.0 * tc) + (-1.0 * tr)
           + ( 1.0 * bl) + ( 2.0 * bc) + ( 1.0 * br);

    let mag = sqrt(gx * gx + gy * gy);

    // Threshold into a crisp outline: green edges on a dark backdrop (opaque, so
    // the panel reads like a little monitor).
    let on = step(params.threshold, mag);
    let col = mix(
        vec4<f32>(0.02, 0.02, 0.04, 1.0),
        vec4<f32>(0.10, 1.00, 0.40, 1.0),
        on,
    );
    textureStore(dst, p, col);
}
