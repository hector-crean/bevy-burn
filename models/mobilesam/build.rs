//! Import the MobileSAM encoder + decoder via burn-onnx (pure Burn — no ort).
//!
//! The decoder uses ONNX `OneHot`; burn-onnx 0.21 imports it but emits
//! `one_hot_fill(..)` without the output-rank const generic (E0284). Both
//! `OneHot` outputs here are rank 2 (rank-1 indices + 1), so we post-patch the
//! generated code to add `::<2>`.

use burn_onnx::ModelGen;

fn main() {
    println!("cargo:rerun-if-changed=assets");
    println!("cargo::rustc-check-cfg=cfg(encoder_available)");
    println!("cargo::rustc-check-cfg=cfg(decoder_available)");

    import("mobilesam_encoder", "encoder");
    import("mobilesam_decoder", "decoder");
    patch_one_hot_fill("model/decoder/mobilesam_decoder.rs", 2);
}

/// Work around a burn-onnx 0.21 codegen gap: it emits `one_hot_fill(..)` without
/// the required output-rank const generic. Insert `::<D2>` at the call sites.
fn patch_one_hot_fill(rel_rs: &str, d2: usize) {
    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    let path = format!("{out}/{rel_rs}");
    if let Ok(src) = std::fs::read_to_string(&path) {
        if src.contains("one_hot_fill(") {
            let fixed = src.replace("one_hot_fill(", &format!("one_hot_fill::<{d2}>("));
            std::fs::write(&path, fixed).expect("write patched codegen");
            println!("cargo:warning=patched one_hot_fill -> ::<{d2}> in {rel_rs}");
        }
    }
}

fn import(stem: &str, feature: &str) {
    let path = format!("assets/{stem}.onnx");
    if std::path::Path::new(&path).exists() {
        println!("cargo:warning=Importing {stem} via burn-onnx...");
        println!("cargo::rustc-cfg={feature}_available");
        ModelGen::new()
            .input(&path)
            .out_dir(&format!("model/{feature}/"))
            .run_from_script();
    } else {
        println!("cargo:warning=mobilesam ONNX not found at {path}");
    }
}
