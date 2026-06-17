# Bevy 0.18 API Changes

The code was written for Bevy 0.15 but we're using Bevy 0.18. Here are the key API changes:

## Issues Found

1. **`bevy::log` and `bevy::pbr` modules** - May not be at those paths in 0.18
2. **`AmbientLight` and `DirectionalLight`** - API changed
3. **Mesh creation** - `PrimitiveTopology`, `Indices`, `RenderAssetUsages` are private
4. **`MeshMaterial3d`** - Doesn't exist or is named differently
5. **Query methods** - `get_single()` doesn't exist, should use `single()`
6. **UI Bundles** - `BorderRadius` may not bundle the same way
7. **Tensor creation** - Burn API changed for `from_floats`

## Recommendations

Since Bevy 0.18 is very new (Jan 2026), we have two options:

### Option 1: Downgrade to Bevy 0.15
The most stable, well-documented version. Change in Cargo.toml:
```toml
bevy = "0.15"
```

### Option 2: Wait for Bevy 0.18 stabilization
Keep current version but accept that APIs are still in flux.

### Option 3: Create minimal working example
Strip down to basic functionality that compiles, add features incrementally.

## Immediate Fix

I'll create a minimal version that compiles and demonstrates the concept.
