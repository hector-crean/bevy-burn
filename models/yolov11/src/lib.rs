//! # `yolov11`
//!
//! Pure-Burn YOLOv11 inference. ONNX weights are imported at build
//! time via [`burn-onnx`](https://crates.io/crates/burn-onnx) — `build.rs`
//! drops a `<variant>.rs` model module + `<variant>.bpk` weight file
//! into `OUT_DIR`, both of which we embed via `include!` /
//! `include_bytes!`. The resulting binary is self-contained: no
//! external weight files at runtime.
//!
//! The crate is part of the `models/` convention — it depends only on
//! Burn + image, never on `flow` / Arrow / domain types. Stage wrappers
//! (`flow::Stage` impls, Arrow schemas, queue dispatch) belong in
//! domain stage crates that consume this one.
//!
//! ## Quick start
//!
//! ```rust,ignore
//! use yolov11::{detect, YoloConfig, YoloVariant};
//! use burn::backend::NdArray;
//! use image::open;
//!
//! let image = open("test.jpg").unwrap();
//! let config = YoloConfig::new(YoloVariant::V11Nano)
//!     .with_confidence_threshold(0.5);
//! let device = Default::default();
//! let detections = detect::<NdArray>(&image, &config, &device).unwrap();
//! for d in &detections {
//!     println!(
//!         "{}: {:.2}% at ({:.0}, {:.0}, {:.0}, {:.0})",
//!         d.class_name.as_deref().unwrap_or("?"),
//!         d.confidence * 100.0,
//!         d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2,
//!     );
//! }
//! ```
//!
//! ## Variants and weights
//!
//! Variants are gated behind cargo features (`yolov11n`, `yolov11s`,
//! `yolov11m`, `yolov11l`, `yolov11x`). The matching ONNX file
//! (`assets/yolo11n.onnx`, etc.) must be present at build time, or
//! the variant compiles out — `YoloVariant::is_available()` reports
//! the truth at runtime. Run `scripts/download.sh` to fetch a weight
//! file before building.

// Required for burn-onnx generated code that uses alloc::vec.
extern crate alloc;

use anyhow::Result;
use burn::tensor::backend::Backend;
use image::DynamicImage;
use thiserror::Error;

pub mod geometry;
pub mod image_source;
pub mod model;
pub mod postprocessing;
pub mod preprocessing;

pub use geometry::{BoundingBox, Detection, LetterboxInfo, PreprocessMeta, Size2D};
pub use image_source::{
    ImageSource, PixelFormat, RawImageData, preprocess_from_source,
    preprocess_from_source_bilinear,
};
pub use model::{YoloConfig, YoloVariant, YoloVersion};
pub use postprocessing::{PostprocessConfig, draw_detections, non_maximum_suppression};
pub use preprocessing::PreprocessConfig;

/// COCO class names for YOLO models trained on COCO. `class_id = 0` is
/// `"person"`, which is the only class rabona's first vision pass cares
/// about (player detection).
pub const COCO_CLASSES: &[&str] = &[
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

#[derive(Debug, Error)]
pub enum YoloError {
    #[error("model variant {0} is not enabled. Enable the feature in Cargo.toml")]
    VariantNotEnabled(String),
    #[error("model file not found: {0}")]
    ModelNotFound(String),
    #[error("preprocessing error: {0}")]
    PreprocessingError(String),
    #[error("inference error: {0}")]
    InferenceError(String),
    #[error("postprocessing error: {0}")]
    PostprocessingError(String),
}

// ============================================================================
// Per-variant detection entry points. Each is gated on both the cargo
// feature AND `<variant>_model_available`, set by build.rs only when
// the ONNX file is present. Without weights the function compiles out.
// ============================================================================

#[cfg(all(feature = "yolov11n", yolov11n_model_available))]
pub fn detect_v11_nano<B: Backend>(
    image: &DynamicImage,
    config: &YoloConfig,
    device: &B::Device,
) -> Result<Vec<Detection>> {
    use model::yolov11n;
    let preprocess_config = PreprocessConfig {
        input_size: config.input_size,
        ..Default::default()
    };
    let (input_tensor, meta) =
        preprocessing::preprocess_image_with_config::<B>(image, &preprocess_config, device)?;
    let model: yolov11n::Model<B> = yolov11n::load_from_embedded_bytes(device);
    let output = model.forward(input_tensor);
    let postprocess_config = PostprocessConfig {
        confidence_threshold: config.confidence_threshold,
        iou_threshold: config.iou_threshold,
        max_detections: config.max_detections,
        class_names: Some(COCO_CLASSES.iter().map(|s| (*s).to_string()).collect()),
    };
    postprocessing::postprocess(output, &meta, &postprocess_config)
}

#[cfg(all(feature = "yolov11s", yolov11s_model_available))]
pub fn detect_v11_small<B: Backend>(
    image: &DynamicImage,
    config: &YoloConfig,
    device: &B::Device,
) -> Result<Vec<Detection>> {
    use model::yolov11s;
    let preprocess_config = PreprocessConfig {
        input_size: config.input_size,
        ..Default::default()
    };
    let (input_tensor, meta) =
        preprocessing::preprocess_image_with_config::<B>(image, &preprocess_config, device)?;
    let model: yolov11s::Model<B> = yolov11s::load_from_embedded_bytes(device);
    let output = model.forward(input_tensor);
    let postprocess_config = PostprocessConfig {
        confidence_threshold: config.confidence_threshold,
        iou_threshold: config.iou_threshold,
        max_detections: config.max_detections,
        class_names: Some(COCO_CLASSES.iter().map(|s| (*s).to_string()).collect()),
    };
    postprocessing::postprocess(output, &meta, &postprocess_config)
}

#[cfg(all(feature = "yolov11m", yolov11m_model_available))]
pub fn detect_v11_medium<B: Backend>(
    image: &DynamicImage,
    config: &YoloConfig,
    device: &B::Device,
) -> Result<Vec<Detection>> {
    use model::yolov11m;
    let preprocess_config = PreprocessConfig {
        input_size: config.input_size,
        ..Default::default()
    };
    let (input_tensor, meta) =
        preprocessing::preprocess_image_with_config::<B>(image, &preprocess_config, device)?;
    let model: yolov11m::Model<B> = yolov11m::load_from_embedded_bytes(device);
    let output = model.forward(input_tensor);
    let postprocess_config = PostprocessConfig {
        confidence_threshold: config.confidence_threshold,
        iou_threshold: config.iou_threshold,
        max_detections: config.max_detections,
        class_names: Some(COCO_CLASSES.iter().map(|s| (*s).to_string()).collect()),
    };
    postprocessing::postprocess(output, &meta, &postprocess_config)
}

#[cfg(all(feature = "yolov11l", yolov11l_model_available))]
pub fn detect_v11_large<B: Backend>(
    image: &DynamicImage,
    config: &YoloConfig,
    device: &B::Device,
) -> Result<Vec<Detection>> {
    use model::yolov11l;
    let preprocess_config = PreprocessConfig {
        input_size: config.input_size,
        ..Default::default()
    };
    let (input_tensor, meta) =
        preprocessing::preprocess_image_with_config::<B>(image, &preprocess_config, device)?;
    let model: yolov11l::Model<B> = yolov11l::load_from_embedded_bytes(device);
    let output = model.forward(input_tensor);
    let postprocess_config = PostprocessConfig {
        confidence_threshold: config.confidence_threshold,
        iou_threshold: config.iou_threshold,
        max_detections: config.max_detections,
        class_names: Some(COCO_CLASSES.iter().map(|s| (*s).to_string()).collect()),
    };
    postprocessing::postprocess(output, &meta, &postprocess_config)
}

#[cfg(all(feature = "yolov11x", yolov11x_model_available))]
pub fn detect_v11_xlarge<B: Backend>(
    image: &DynamicImage,
    config: &YoloConfig,
    device: &B::Device,
) -> Result<Vec<Detection>> {
    use model::yolov11x;
    let preprocess_config = PreprocessConfig {
        input_size: config.input_size,
        ..Default::default()
    };
    let (input_tensor, meta) =
        preprocessing::preprocess_image_with_config::<B>(image, &preprocess_config, device)?;
    let model: yolov11x::Model<B> = yolov11x::load_from_embedded_bytes(device);
    let output = model.forward(input_tensor);
    let postprocess_config = PostprocessConfig {
        confidence_threshold: config.confidence_threshold,
        iou_threshold: config.iou_threshold,
        max_detections: config.max_detections,
        class_names: Some(COCO_CLASSES.iter().map(|s| (*s).to_string()).collect()),
    };
    postprocessing::postprocess(output, &meta, &postprocess_config)
}

/// Dispatch to the right variant's `detect_*` function. Returns
/// [`YoloError::VariantNotEnabled`] for any variant whose feature is
/// off OR whose ONNX wasn't present at build time.
#[allow(unused_variables)]
pub fn detect<B: Backend>(
    image: &DynamicImage,
    config: &YoloConfig,
    device: &B::Device,
) -> Result<Vec<Detection>> {
    match config.variant {
        #[cfg(all(feature = "yolov11n", yolov11n_model_available))]
        YoloVariant::V11Nano => detect_v11_nano::<B>(image, config, device),
        #[cfg(all(feature = "yolov11s", yolov11s_model_available))]
        YoloVariant::V11Small => detect_v11_small::<B>(image, config, device),
        #[cfg(all(feature = "yolov11m", yolov11m_model_available))]
        YoloVariant::V11Medium => detect_v11_medium::<B>(image, config, device),
        #[cfg(all(feature = "yolov11l", yolov11l_model_available))]
        YoloVariant::V11Large => detect_v11_large::<B>(image, config, device),
        #[cfg(all(feature = "yolov11x", yolov11x_model_available))]
        YoloVariant::V11ExtraLarge => detect_v11_xlarge::<B>(image, config, device),
        #[allow(unreachable_patterns)]
        variant => Err(YoloError::VariantNotEnabled(variant.to_string()).into()),
    }
}

/// Same as [`detect`] but takes any [`ImageSource`]. Skips the
/// `DynamicImage` round-trip — useful when raw bytes already live
/// somewhere (Arrow `Binary` cell, video decoder buffer, etc.).
#[allow(unused_variables)]
pub fn detect_from_source<B: Backend, S: ImageSource>(
    source: &S,
    config: &YoloConfig,
    device: &B::Device,
) -> Result<Vec<Detection>> {
    let preprocess_config = PreprocessConfig {
        input_size: config.input_size,
        ..Default::default()
    };
    let (input_tensor, meta) =
        image_source::preprocess_from_source::<B, S>(source, &preprocess_config, device)?;

    // Annotated explicitly because when no variant feature is enabled
    // every `match` arm below compiles out and rustc loses the link
    // back to `B` from the wildcard's `return`.
    let output: burn::tensor::Tensor<B, 3> = match config.variant {
        #[cfg(all(feature = "yolov11n", yolov11n_model_available))]
        YoloVariant::V11Nano => {
            let model: model::yolov11n::Model<B> = model::yolov11n::load_from_embedded_bytes(device);
            model.forward(input_tensor)
        }
        #[cfg(all(feature = "yolov11s", yolov11s_model_available))]
        YoloVariant::V11Small => {
            let model: model::yolov11s::Model<B> = model::yolov11s::load_from_embedded_bytes(device);
            model.forward(input_tensor)
        }
        #[cfg(all(feature = "yolov11m", yolov11m_model_available))]
        YoloVariant::V11Medium => {
            let model: model::yolov11m::Model<B> = model::yolov11m::load_from_embedded_bytes(device);
            model.forward(input_tensor)
        }
        #[cfg(all(feature = "yolov11l", yolov11l_model_available))]
        YoloVariant::V11Large => {
            let model: model::yolov11l::Model<B> = model::yolov11l::load_from_embedded_bytes(device);
            model.forward(input_tensor)
        }
        #[cfg(all(feature = "yolov11x", yolov11x_model_available))]
        YoloVariant::V11ExtraLarge => {
            let model: model::yolov11x::Model<B> = model::yolov11x::load_from_embedded_bytes(device);
            model.forward(input_tensor)
        }
        #[allow(unreachable_patterns)]
        variant => return Err(YoloError::VariantNotEnabled(variant.to_string()).into()),
    };

    let postprocess_config = PostprocessConfig {
        confidence_threshold: config.confidence_threshold,
        iou_threshold: config.iou_threshold,
        max_detections: config.max_detections,
        class_names: Some(COCO_CLASSES.iter().map(|s| (*s).to_string()).collect()),
    };
    postprocessing::postprocess(output, &meta, &postprocess_config)
}

/// Run [`detect`] on each image, sequentially.
pub fn detect_batch<B: Backend>(
    images: &[DynamicImage],
    config: &YoloConfig,
    device: &B::Device,
) -> Result<Vec<Vec<Detection>>> {
    images.iter().map(|img| detect::<B>(img, config, device)).collect()
}

/// Run [`detect`] and draw the boxes on a copy of the image. Used by
/// the `detect` example.
pub fn detect_and_visualize<B: Backend>(
    image: &DynamicImage,
    config: &YoloConfig,
    device: &B::Device,
) -> Result<(Vec<Detection>, image::RgbImage)> {
    let detections = detect::<B>(image, config, device)?;
    let visualization = draw_detections(image, &detections);
    Ok((detections, visualization))
}

#[must_use]
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[must_use]
pub fn available_variants() -> Vec<YoloVariant> {
    YoloVariant::available_variants()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_set() {
        assert!(!version().is_empty());
    }

    #[test]
    fn coco_classes_count_is_80() {
        assert_eq!(COCO_CLASSES.len(), 80);
        assert_eq!(COCO_CLASSES[0], "person");
        assert_eq!(COCO_CLASSES[79], "toothbrush");
    }
}
