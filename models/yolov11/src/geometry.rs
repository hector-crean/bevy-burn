//! Minimal geometry + detection types used by the yolov11 model.
//!
//! Inlined here on purpose: the `models/` convention is "each model
//! crate stays portable". Two model crates aren't enough evidence to
//! extract a shared types crate (and the previous one — `bild_core` —
//! ended up dragging in serde + utoipa + bevy via feature flags every
//! time something needed `Detection`). We can extract later if a
//! third or fourth crate keeps redefining the same shapes.

use serde::{Deserialize, Serialize};

/// Width × height pair in image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Size2D {
    pub width: f32,
    pub height: f32,
}

impl Size2D {
    #[inline]
    #[must_use]
    pub const fn new(width: f32, height: f32) -> Self {
        Self { width, height }
    }
}

/// Axis-aligned bounding box in `(x1, y1)`–`(x2, y2)` corner form.
///
/// Coordinates are floats in pixel space (model output decoder produces
/// fractional values; rounding is the caller's concern).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BoundingBox {
    #[inline]
    #[must_use]
    pub const fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self { x1, y1, x2, y2 }
    }

    /// Build from a YOLO-style centre + size: `(cx, cy, w, h)`.
    #[inline]
    #[must_use]
    pub fn from_center(cx: f32, cy: f32, w: f32, h: f32) -> Self {
        Self {
            x1: cx - w / 2.0,
            y1: cy - h / 2.0,
            x2: cx + w / 2.0,
            y2: cy + h / 2.0,
        }
    }

    #[inline]
    #[must_use]
    pub fn width(&self) -> f32 {
        self.x2 - self.x1
    }

    #[inline]
    #[must_use]
    pub fn height(&self) -> f32 {
        self.y2 - self.y1
    }

    #[inline]
    #[must_use]
    pub fn area(&self) -> f32 {
        let w = self.width().max(0.0);
        let h = self.height().max(0.0);
        w * h
    }

    /// Clamp the box to the rectangle `[0, width] × [0, height]`.
    /// Used to keep detections inside the original image after the
    /// letterbox transform reverses padding.
    #[must_use]
    pub fn clamp(&self, width: f32, height: f32) -> Self {
        Self {
            x1: self.x1.max(0.0).min(width),
            y1: self.y1.max(0.0).min(height),
            x2: self.x2.max(0.0).min(width),
            y2: self.y2.max(0.0).min(height),
        }
    }

    /// Intersection-over-union with another box. Used by NMS.
    #[must_use]
    pub fn iou(&self, other: &Self) -> f32 {
        let inter_x1 = self.x1.max(other.x1);
        let inter_y1 = self.y1.max(other.y1);
        let inter_x2 = self.x2.min(other.x2);
        let inter_y2 = self.y2.min(other.y2);

        let inter_w = (inter_x2 - inter_x1).max(0.0);
        let inter_h = (inter_y2 - inter_y1).max(0.0);
        let inter = inter_w * inter_h;

        let union = self.area() + other.area() - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }
}

/// Information about how an image was letterboxed before being fed to
/// the model — `transform_to_original` uses this to map model-space
/// coordinates back into source-image space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LetterboxInfo {
    /// Padding added on the left + right edges (half on each side).
    pub pad_x: f32,
    /// Padding added on the top + bottom edges (half on each side).
    pub pad_y: f32,
    /// Width after scaling, before padding.
    pub scaled_width: f32,
    /// Height after scaling, before padding.
    pub scaled_height: f32,
}

/// Metadata captured by `preprocessing` so detections can be projected
/// back to the original image.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreprocessMeta {
    pub original_size: Size2D,
    pub input_size: Size2D,
    pub letterbox: Option<LetterboxInfo>,
    pub scale: f32,
}

impl PreprocessMeta {
    #[must_use]
    pub fn resize(
        original_width: u32,
        original_height: u32,
        input_width: u32,
        input_height: u32,
    ) -> Self {
        let scale_x = input_width as f32 / original_width as f32;
        let scale_y = input_height as f32 / original_height as f32;
        Self {
            original_size: Size2D::new(original_width as f32, original_height as f32),
            input_size: Size2D::new(input_width as f32, input_height as f32),
            letterbox: None,
            scale: scale_x.min(scale_y),
        }
    }

    #[must_use]
    pub fn letterbox(
        original_width: u32,
        original_height: u32,
        input_width: u32,
        input_height: u32,
    ) -> Self {
        let scale = (input_width as f32 / original_width as f32)
            .min(input_height as f32 / original_height as f32);

        let new_width = (original_width as f32 * scale).round();
        let new_height = (original_height as f32 * scale).round();

        let pad_x = (input_width as f32 - new_width) / 2.0;
        let pad_y = (input_height as f32 - new_height) / 2.0;

        Self {
            original_size: Size2D::new(original_width as f32, original_height as f32),
            input_size: Size2D::new(input_width as f32, input_height as f32),
            letterbox: Some(LetterboxInfo {
                pad_x,
                pad_y,
                scaled_width: new_width,
                scaled_height: new_height,
            }),
            scale,
        }
    }

    /// Map a coordinate from model-input space back to the original
    /// image. Reverses both the letterbox padding and the resize scale.
    #[must_use]
    pub fn transform_to_original(&self, x: f32, y: f32) -> (f32, f32) {
        if let Some(lb) = &self.letterbox {
            ((x - lb.pad_x) / self.scale, (y - lb.pad_y) / self.scale)
        } else {
            let scale_x = self.original_size.width / self.input_size.width;
            let scale_y = self.original_size.height / self.input_size.height;
            (x * scale_x, y * scale_y)
        }
    }
}

/// One detection from the model after NMS.
///
/// `class_name` is filled in by `postprocess` if the postprocess config
/// carries a class-name table (we always pass [`crate::COCO_CLASSES`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Detection {
    pub bbox: BoundingBox,
    pub class_id: usize,
    pub class_name: Option<String>,
    pub confidence: f32,
}

impl Detection {
    #[must_use]
    pub fn iou(&self, other: &Self) -> f32 {
        self.bbox.iou(&other.bbox)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounding_box_from_center_round_trips() {
        let bbox = BoundingBox::from_center(100.0, 100.0, 50.0, 30.0);
        assert_eq!(bbox.x1, 75.0);
        assert_eq!(bbox.y1, 85.0);
        assert_eq!(bbox.x2, 125.0);
        assert_eq!(bbox.y2, 115.0);
    }

    #[test]
    fn bounding_box_iou_partial_overlap() {
        let a = BoundingBox::new(0.0, 0.0, 100.0, 100.0);
        let b = BoundingBox::new(50.0, 50.0, 150.0, 150.0);
        // intersection 50x50 = 2500; union = 17500; iou ~= 0.143
        let iou = a.iou(&b);
        assert!((iou - 0.143).abs() < 0.01);
    }

    #[test]
    fn bounding_box_iou_no_overlap_is_zero() {
        let a = BoundingBox::new(0.0, 0.0, 50.0, 50.0);
        let b = BoundingBox::new(100.0, 100.0, 150.0, 150.0);
        assert_eq!(a.iou(&b), 0.0);
    }

    #[test]
    fn bounding_box_clamp_keeps_inside_image() {
        let b = BoundingBox::new(-10.0, -10.0, 1000.0, 1000.0);
        let clamped = b.clamp(640.0, 480.0);
        assert_eq!(clamped, BoundingBox::new(0.0, 0.0, 640.0, 480.0));
    }

    #[test]
    fn preprocess_meta_letterbox_roundtrips_a_pixel() {
        let meta = PreprocessMeta::letterbox(1920, 1080, 640, 640);
        let (x, y) = meta.transform_to_original(320.0, 270.0);
        assert!(x > 0.0 && x < 1920.0);
        assert!(y > 0.0 && y < 1080.0);
    }
}
