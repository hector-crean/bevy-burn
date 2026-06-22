//! YOLO output → `Detection` postprocessing.
//!
//! Decodes the model's `[batch, 84, num_boxes]` output tensor (4 bbox
//! values + 80 class scores per box for COCO-trained YOLO), thresholds
//! by confidence, projects coordinates back to the original image via
//! [`PreprocessMeta`], and runs NMS.

use anyhow::Result;
use burn::tensor::{Tensor, backend::Backend};

use crate::COCO_CLASSES;
use crate::geometry::{BoundingBox, Detection, PreprocessMeta};

#[derive(Debug, Clone)]
pub struct PostprocessConfig {
    pub confidence_threshold: f32,
    pub iou_threshold: f32,
    pub max_detections: usize,
    pub class_names: Option<Vec<String>>,
}

impl Default for PostprocessConfig {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.25,
            iou_threshold: 0.45,
            max_detections: 300,
            class_names: None,
        }
    }
}

impl PostprocessConfig {
    #[must_use]
    pub fn with_coco_classes() -> Self {
        Self {
            class_names: Some(COCO_CLASSES.iter().map(|s| (*s).to_string()).collect()),
            ..Default::default()
        }
    }
}

/// Process a single batch of YOLO output and extract detections.
///
/// YOLO output format: `[batch, 4 + num_classes, num_boxes]`. The bbox
/// is `(cx, cy, w, h)` in model-input coordinates; we transpose to
/// `[batch, num_boxes, attrs]`, threshold per box, transform back to
/// the original image, and NMS.
pub fn postprocess<B: Backend>(
    output: Tensor<B, 3>,
    meta: &PreprocessMeta,
    config: &PostprocessConfig,
) -> Result<Vec<Detection>> {
    let output = output.swap_dims(1, 2);
    let output_data = output.to_data();
    let values = output_data
        .as_slice::<f32>()
        .map_err(|e| anyhow::anyhow!("failed to convert tensor data: {e:?}"))?;

    let [batch_size, num_boxes, num_attrs] = output.dims();
    let num_classes = num_attrs - 4;
    assert!(batch_size >= 1, "expected at least 1 batch");

    let mut raw = Vec::new();
    for box_idx in 0..num_boxes {
        let offset = box_idx * num_attrs;
        let cx = values[offset];
        let cy = values[offset + 1];
        let w = values[offset + 2];
        let h = values[offset + 3];

        let class_scores = &values[offset + 4..offset + 4 + num_classes];
        let (best_class, &best_score) = class_scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .expect("non-empty class scores");

        if best_score < config.confidence_threshold {
            continue;
        }

        let bbox = BoundingBox::from_center(cx, cy, w, h);
        let (x1, y1) = meta.transform_to_original(bbox.x1, bbox.y1);
        let (x2, y2) = meta.transform_to_original(bbox.x2, bbox.y2);
        let transformed = BoundingBox::new(x1, y1, x2, y2)
            .clamp(meta.original_size.width, meta.original_size.height);

        let class_name = config
            .class_names
            .as_ref()
            .and_then(|names| names.get(best_class).cloned());

        raw.push(Detection {
            bbox: transformed,
            class_id: best_class,
            class_name,
            confidence: best_score,
        });
    }

    let filtered = non_maximum_suppression(raw, config.iou_threshold);
    Ok(filtered.into_iter().take(config.max_detections).collect())
}

/// Per-class NMS: keep the highest-scoring box, drop overlapping
/// boxes of the same class above `iou_threshold`, repeat.
#[must_use]
pub fn non_maximum_suppression(
    mut detections: Vec<Detection>,
    iou_threshold: f32,
) -> Vec<Detection> {
    detections.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut keep = Vec::new();
    while !detections.is_empty() {
        let best = detections.remove(0);
        let best_class = best.class_id;
        let best_bbox = best.bbox;
        keep.push(best);
        detections.retain(|det| det.class_id != best_class || best_bbox.iou(&det.bbox) < iou_threshold);
    }
    keep
}

/// Class-agnostic NMS — every overlapping detection is suppressed
/// regardless of class. Useful when downstream re-classifies.
#[must_use]
pub fn non_maximum_suppression_agnostic(
    mut detections: Vec<Detection>,
    iou_threshold: f32,
) -> Vec<Detection> {
    detections.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut keep = Vec::new();
    while !detections.is_empty() {
        let best = detections.remove(0);
        let best_bbox = best.bbox;
        keep.push(best);
        detections.retain(|det| best_bbox.iou(&det.bbox) < iou_threshold);
    }
    keep
}

/// Draw bounding boxes on an image. Used by the `detect` example;
/// not on the inference hot path.
#[must_use]
pub fn draw_detections(image: &image::DynamicImage, detections: &[Detection]) -> image::RgbImage {
    let (width, height) = (image.width(), image.height());
    let mut output = image.to_rgb8();

    for det in detections {
        let x1 = det.bbox.x1 as u32;
        let y1 = det.bbox.y1 as u32;
        let x2 = det.bbox.x2.min(width as f32 - 1.0) as u32;
        let y2 = det.bbox.y2.min(height as f32 - 1.0) as u32;
        let color = class_color(det.class_id);

        for x in x1..=x2 {
            if y1 < height {
                output.put_pixel(x, y1, color);
            }
            if y2 < height {
                output.put_pixel(x, y2, color);
            }
        }
        for y in y1..=y2 {
            if x1 < width {
                output.put_pixel(x1, y, color);
            }
            if x2 < width {
                output.put_pixel(x2, y, color);
            }
        }
    }
    output
}

fn class_color(class_id: usize) -> image::Rgb<u8> {
    let colors = [
        image::Rgb([255, 0, 0]),
        image::Rgb([0, 255, 0]),
        image::Rgb([0, 0, 255]),
        image::Rgb([255, 255, 0]),
        image::Rgb([255, 0, 255]),
        image::Rgb([0, 255, 255]),
        image::Rgb([255, 128, 0]),
        image::Rgb([128, 0, 255]),
        image::Rgb([0, 255, 128]),
        image::Rgb([255, 128, 128]),
    ];
    colors[class_id % colors.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_keeps_highest_per_class() {
        let detections = vec![
            Detection {
                bbox: BoundingBox::new(0.0, 0.0, 100.0, 100.0),
                class_id: 0,
                class_name: Some("person".to_string()),
                confidence: 0.9,
            },
            Detection {
                bbox: BoundingBox::new(10.0, 10.0, 110.0, 110.0),
                class_id: 0,
                class_name: Some("person".to_string()),
                confidence: 0.8,
            },
            Detection {
                bbox: BoundingBox::new(200.0, 200.0, 300.0, 300.0),
                class_id: 0,
                class_name: Some("person".to_string()),
                confidence: 0.7,
            },
        ];
        let filtered = non_maximum_suppression(detections, 0.5);
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0].confidence, 0.9);
        assert_eq!(filtered[1].confidence, 0.7);
    }

    #[test]
    fn nms_keeps_distinct_classes() {
        let detections = vec![
            Detection {
                bbox: BoundingBox::new(0.0, 0.0, 100.0, 100.0),
                class_id: 0,
                class_name: None,
                confidence: 0.9,
            },
            Detection {
                bbox: BoundingBox::new(10.0, 10.0, 110.0, 110.0),
                class_id: 1,
                class_name: None,
                confidence: 0.8,
            },
        ];
        let filtered = non_maximum_suppression(detections, 0.5);
        assert_eq!(filtered.len(), 2);
    }

    #[test]
    fn default_postprocess_thresholds() {
        let config = PostprocessConfig::default();
        assert_eq!(config.confidence_threshold, 0.25);
        assert_eq!(config.iou_threshold, 0.45);
        assert_eq!(config.max_detections, 300);
    }
}
