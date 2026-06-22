//! YOLO variant + config types.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum YoloVersion {
    V11,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum YoloVariant {
    V11Nano,
    V11Small,
    V11Medium,
    V11Large,
    V11ExtraLarge,
}

impl YoloVariant {
    #[must_use]
    pub fn version(&self) -> YoloVersion {
        YoloVersion::V11
    }

    /// Short stem used in filenames (`yolo11n` etc).
    #[must_use]
    pub fn model_name(&self) -> &'static str {
        match self {
            Self::V11Nano => "yolo11n",
            Self::V11Small => "yolo11s",
            Self::V11Medium => "yolo11m",
            Self::V11Large => "yolo11l",
            Self::V11ExtraLarge => "yolo11x",
        }
    }

    #[must_use]
    pub fn onnx_filename(&self) -> &'static str {
        match self {
            Self::V11Nano => "yolo11n.onnx",
            Self::V11Small => "yolo11s.onnx",
            Self::V11Medium => "yolo11m.onnx",
            Self::V11Large => "yolo11l.onnx",
            Self::V11ExtraLarge => "yolo11x.onnx",
        }
    }

    /// Cargo feature flag that gates the variant.
    #[must_use]
    pub fn feature_name(&self) -> &'static str {
        match self {
            Self::V11Nano => "yolov11n",
            Self::V11Small => "yolov11s",
            Self::V11Medium => "yolov11m",
            Self::V11Large => "yolov11l",
            Self::V11ExtraLarge => "yolov11x",
        }
    }

    #[must_use]
    pub fn input_size(&self) -> (u32, u32) {
        (640, 640)
    }

    #[must_use]
    pub fn num_classes(&self) -> usize {
        80
    }

    /// `true` iff the feature is enabled AND the matching ONNX file
    /// was present at build time (so `burn-onnx` actually emitted
    /// the model module).
    #[must_use]
    pub fn is_available(&self) -> bool {
        match self {
            Self::V11Nano => cfg!(all(feature = "yolov11n", yolov11n_model_available)),
            Self::V11Small => cfg!(all(feature = "yolov11s", yolov11s_model_available)),
            Self::V11Medium => cfg!(all(feature = "yolov11m", yolov11m_model_available)),
            Self::V11Large => cfg!(all(feature = "yolov11l", yolov11l_model_available)),
            Self::V11ExtraLarge => cfg!(all(feature = "yolov11x", yolov11x_model_available)),
        }
    }

    #[must_use]
    #[allow(unused_mut)]
    pub fn available_variants() -> Vec<Self> {
        let mut variants = Vec::new();
        #[cfg(all(feature = "yolov11n", yolov11n_model_available))]
        variants.push(Self::V11Nano);
        #[cfg(all(feature = "yolov11s", yolov11s_model_available))]
        variants.push(Self::V11Small);
        #[cfg(all(feature = "yolov11m", yolov11m_model_available))]
        variants.push(Self::V11Medium);
        #[cfg(all(feature = "yolov11l", yolov11l_model_available))]
        variants.push(Self::V11Large);
        #[cfg(all(feature = "yolov11x", yolov11x_model_available))]
        variants.push(Self::V11ExtraLarge);
        variants
    }
}

impl std::fmt::Display for YoloVariant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.model_name())
    }
}

impl std::str::FromStr for YoloVariant {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "n" | "v11n" | "yolo11n" | "yolov11n" | "11n" => Ok(Self::V11Nano),
            "s" | "v11s" | "yolo11s" | "yolov11s" | "11s" => Ok(Self::V11Small),
            "m" | "v11m" | "yolo11m" | "yolov11m" | "11m" => Ok(Self::V11Medium),
            "l" | "v11l" | "yolo11l" | "yolov11l" | "11l" => Ok(Self::V11Large),
            "x" | "v11x" | "yolo11x" | "yolov11x" | "11x" => Ok(Self::V11ExtraLarge),
            _ => Err(format!("unknown YOLO variant: {s}")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct YoloConfig {
    pub variant: YoloVariant,
    pub input_size: (u32, u32),
    pub num_classes: usize,
    pub confidence_threshold: f32,
    pub iou_threshold: f32,
    pub max_detections: usize,
}

impl Default for YoloConfig {
    fn default() -> Self {
        Self {
            variant: YoloVariant::V11Nano,
            input_size: (640, 640),
            num_classes: 80,
            confidence_threshold: 0.25,
            iou_threshold: 0.45,
            max_detections: 300,
        }
    }
}

impl YoloConfig {
    #[must_use]
    pub fn new(variant: YoloVariant) -> Self {
        Self {
            variant,
            input_size: variant.input_size(),
            num_classes: variant.num_classes(),
            ..Default::default()
        }
    }

    #[must_use]
    pub fn with_confidence_threshold(mut self, threshold: f32) -> Self {
        self.confidence_threshold = threshold;
        self
    }

    #[must_use]
    pub fn with_iou_threshold(mut self, threshold: f32) -> Self {
        self.iou_threshold = threshold;
        self
    }

    #[must_use]
    pub fn with_max_detections(mut self, max: usize) -> Self {
        self.max_detections = max;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_names() {
        assert_eq!(YoloVariant::V11Nano.model_name(), "yolo11n");
        assert_eq!(YoloVariant::V11ExtraLarge.model_name(), "yolo11x");
    }

    #[test]
    fn variant_from_str_aliases() {
        assert_eq!("yolov11n".parse::<YoloVariant>().unwrap(), YoloVariant::V11Nano);
        assert_eq!("11n".parse::<YoloVariant>().unwrap(), YoloVariant::V11Nano);
        assert_eq!("x".parse::<YoloVariant>().unwrap(), YoloVariant::V11ExtraLarge);
    }

    #[test]
    fn default_config_uses_nano() {
        let config = YoloConfig::default();
        assert_eq!(config.variant, YoloVariant::V11Nano);
        assert_eq!(config.input_size, (640, 640));
    }
}
