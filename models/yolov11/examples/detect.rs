//! Run YOLOv11 detection on an image and print the results.
//!
//! Build + run:
//!   1. `models/yolov11/scripts/download.sh yolo11n` (one-shot, fetches
//!      the ONNX file into `assets/`).
//!   2. `cargo run -p yolov11 --example detect -- path/to/image.jpg`
//!
//! Without weights the example builds but exits at runtime with a
//! `VariantNotEnabled` error from [`yolov11::detect`].

use anyhow::Result;
use burn::backend::NdArray;
use yolov11::{YoloConfig, YoloVariant, detect};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).cloned().unwrap_or_else(|| "test.jpg".to_string());

    let image = image::open(&path)?;
    println!("loaded {} ({}x{})", path, image.width(), image.height());

    let config = YoloConfig::new(YoloVariant::V11Nano).with_confidence_threshold(0.4);
    let device = Default::default();
    let detections = detect::<NdArray>(&image, &config, &device)?;

    println!("found {} detection(s):", detections.len());
    for det in &detections {
        println!(
            "  {:>14} {:.2}%  bbox=({:.0}, {:.0}, {:.0}, {:.0})",
            det.class_name.as_deref().unwrap_or("?"),
            det.confidence * 100.0,
            det.bbox.x1,
            det.bbox.y1,
            det.bbox.x2,
            det.bbox.y2,
        );
    }

    Ok(())
}
