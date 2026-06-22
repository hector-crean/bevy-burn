//! Build script: import any present ONNX weights via `burn-onnx` and
//! set per-variant cfg flags so `lib.rs` knows which `detect_*`
//! functions can compile.
//!
//! ONNX assets are gitignored — see `scripts/download.sh` to fetch
//! them. The crate compiles fine without weights; the variant simply
//! reports `is_available() == false` and `detect()` errors with
//! `VariantNotEnabled` at runtime.

use burn_onnx::ModelGen;

fn main() {
    println!("cargo:rerun-if-changed=assets");

    println!("cargo::rustc-check-cfg=cfg(yolov11n_model_available)");
    println!("cargo::rustc-check-cfg=cfg(yolov11s_model_available)");
    println!("cargo::rustc-check-cfg=cfg(yolov11m_model_available)");
    println!("cargo::rustc-check-cfg=cfg(yolov11l_model_available)");
    println!("cargo::rustc-check-cfg=cfg(yolov11x_model_available)");

    #[cfg(feature = "yolov11n")]
    import_if_present("yolo11n", "yolov11n");
    #[cfg(feature = "yolov11s")]
    import_if_present("yolo11s", "yolov11s");
    #[cfg(feature = "yolov11m")]
    import_if_present("yolo11m", "yolov11m");
    #[cfg(feature = "yolov11l")]
    import_if_present("yolo11l", "yolov11l");
    #[cfg(feature = "yolov11x")]
    import_if_present("yolo11x", "yolov11x");
}

#[allow(dead_code)]
fn import_if_present(stem: &str, feature: &str) {
    let path = format!("assets/{stem}.onnx");
    if std::path::Path::new(&path).exists() {
        println!("cargo:warning=Building {stem} via burn-onnx...");
        println!("cargo:rustc-cfg={feature}_model_available");
        ModelGen::new()
            .input(&path)
            .out_dir(&format!("model/{feature}/"))
            .run_from_script();
    } else {
        println!(
            "cargo:warning=ONNX weights for {stem} not found at {path}. Run scripts/download.sh {stem} to fetch."
        );
    }
}
