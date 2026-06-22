//! Generic [`ImageSource`] trait so this crate can do detection without
//! forcing the caller to allocate an [`image::DynamicImage`].
//!
//! Two paths into the model:
//! - `preprocess_image` (in `preprocessing`) takes a `DynamicImage` —
//!   convenient when you have one.
//! - `preprocess_from_source` (here) takes anything that implements
//!   [`ImageSource`]. Use this when raw bytes already live somewhere
//!   (a video decoder buffer, an Arrow `Binary` cell, a memory-mapped
//!   file) and you don't want a copy through `DynamicImage` first.

use anyhow::Result;
use burn::tensor::{Tensor, TensorData, backend::Backend};
use image::{DynamicImage, GenericImageView};

use crate::geometry::PreprocessMeta;
use crate::preprocessing::PreprocessConfig;

/// Common pixel layouts. Use [`PixelFormat::needs_channel_swap`] to
/// figure out whether you need to reorder bytes for RGB output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb,
    Rgba,
    /// BGR — common in OpenCV / GStreamer.
    Bgr,
    Bgra,
    /// Single-channel grayscale; replicated to RGB on read.
    Gray,
}

impl PixelFormat {
    #[must_use]
    pub fn channels(&self) -> usize {
        match self {
            Self::Rgb | Self::Bgr => 3,
            Self::Rgba | Self::Bgra => 4,
            Self::Gray => 1,
        }
    }

    #[must_use]
    pub fn needs_channel_swap(&self) -> bool {
        matches!(self, Self::Bgr | Self::Bgra)
    }

    #[must_use]
    pub fn has_alpha(&self) -> bool {
        matches!(self, Self::Rgba | Self::Bgra)
    }
}

/// Anything that can hand the preprocessor pixel data.
pub trait ImageSource {
    fn width(&self) -> u32;
    fn height(&self) -> u32;
    fn pixel_data(&self) -> &[u8];
    fn pixel_format(&self) -> PixelFormat;

    /// Read an RGB triple at `(x, y)`. Default impl handles every
    /// format in [`PixelFormat`]; override if you have a faster path.
    fn get_rgb(&self, x: u32, y: u32) -> (u8, u8, u8) {
        let format = self.pixel_format();
        let channels = format.channels();
        let idx = (y as usize * self.width() as usize + x as usize) * channels;
        let data = self.pixel_data();

        match format {
            PixelFormat::Rgb | PixelFormat::Rgba => (data[idx], data[idx + 1], data[idx + 2]),
            PixelFormat::Bgr | PixelFormat::Bgra => (data[idx + 2], data[idx + 1], data[idx]),
            PixelFormat::Gray => {
                let g = data[idx];
                (g, g, g)
            }
        }
    }
}

/// Borrowed view over raw pixel bytes. Cheap to construct; the
/// underlying buffer is whatever the caller already has.
pub struct RawImageData<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
    format: PixelFormat,
}

impl<'a> RawImageData<'a> {
    /// # Panics
    /// Panics if `data.len() != width * height * format.channels()`.
    #[must_use]
    pub fn new(data: &'a [u8], width: u32, height: u32, format: PixelFormat) -> Self {
        let expected = width as usize * height as usize * format.channels();
        assert_eq!(
            data.len(),
            expected,
            "data length {} doesn't match expected {expected} ({width}x{height}x{})",
            data.len(),
            format.channels()
        );
        Self {
            data,
            width,
            height,
            format,
        }
    }
}

impl ImageSource for RawImageData<'_> {
    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn pixel_data(&self) -> &[u8] {
        self.data
    }
    fn pixel_format(&self) -> PixelFormat {
        self.format
    }
}

impl ImageSource for DynamicImage {
    fn width(&self) -> u32 {
        GenericImageView::width(self)
    }
    fn height(&self) -> u32 {
        GenericImageView::height(self)
    }
    fn pixel_data(&self) -> &[u8] {
        self.as_bytes()
    }
    fn pixel_format(&self) -> PixelFormat {
        match self {
            DynamicImage::ImageRgb8(_) => PixelFormat::Rgb,
            DynamicImage::ImageRgba8(_) => PixelFormat::Rgba,
            DynamicImage::ImageLuma8(_) => PixelFormat::Gray,
            _ => PixelFormat::Rgb,
        }
    }
    fn get_rgb(&self, x: u32, y: u32) -> (u8, u8, u8) {
        let pixel = self.get_pixel(x, y);
        (pixel[0], pixel[1], pixel[2])
    }
}

/// Letterbox + tensorize an arbitrary [`ImageSource`] in one pass. Uses
/// nearest-neighbour sampling — fast, fine for YOLO's tolerance to mild
/// aliasing. Use [`preprocess_from_source_bilinear`] if quality matters
/// more than throughput.
pub fn preprocess_from_source<B: Backend, S: ImageSource>(
    source: &S,
    config: &PreprocessConfig,
    device: &B::Device,
) -> Result<(Tensor<B, 4>, PreprocessMeta)> {
    let (target_width, target_height) = config.input_size;
    let original_size = (source.width(), source.height());

    let (scale, offset_x, offset_y, new_width, new_height) = if config.letterbox {
        let scale_x = target_width as f32 / original_size.0 as f32;
        let scale_y = target_height as f32 / original_size.1 as f32;
        let scale = scale_x.min(scale_y);

        let new_width = (original_size.0 as f32 * scale).round() as u32;
        let new_height = (original_size.1 as f32 * scale).round() as u32;
        let pad_x = target_width - new_width;
        let pad_y = target_height - new_height;

        (scale, pad_x / 2, pad_y / 2, new_width, new_height)
    } else {
        let scale_x = target_width as f32 / original_size.0 as f32;
        let scale_y = target_height as f32 / original_size.1 as f32;
        (scale_x.min(scale_y), 0, 0, target_width, target_height)
    };

    let size = (target_width * target_height) as usize;
    let mut r_channel = vec![config.letterbox_color; size];
    let mut g_channel = vec![config.letterbox_color; size];
    let mut b_channel = vec![config.letterbox_color; size];

    let factor = if config.normalize { 255.0 } else { 1.0 };

    for dst_y in 0..new_height {
        for dst_x in 0..new_width {
            let src_x = (dst_x as f32 / scale).min(original_size.0 as f32 - 1.0);
            let src_y = (dst_y as f32 / scale).min(original_size.1 as f32 - 1.0);
            let (r, g, b) = source.get_rgb(src_x as u32, src_y as u32);

            let out_x = dst_x + offset_x;
            let out_y = dst_y + offset_y;
            let out_idx = out_y as usize * target_width as usize + out_x as usize;

            r_channel[out_idx] = r as f32 / factor;
            g_channel[out_idx] = g as f32 / factor;
            b_channel[out_idx] = b as f32 / factor;
        }
    }

    let mut pixel_data = Vec::with_capacity(size * 3);
    pixel_data.extend(r_channel);
    pixel_data.extend(g_channel);
    pixel_data.extend(b_channel);

    let data = TensorData::new(
        pixel_data,
        [1, 3, target_height as usize, target_width as usize],
    );
    let tensor = Tensor::from_data(data, device);

    let meta = if config.letterbox {
        PreprocessMeta::letterbox(original_size.0, original_size.1, target_width, target_height)
    } else {
        PreprocessMeta::resize(original_size.0, original_size.1, target_width, target_height)
    };

    Ok((tensor, meta))
}

/// Higher-quality variant — converts the source into a [`DynamicImage`]
/// (handling format swaps where needed) and runs the Lanczos3-based
/// `preprocess_image_with_config` from [`crate::preprocessing`].
pub fn preprocess_from_source_bilinear<B: Backend, S: ImageSource>(
    source: &S,
    config: &PreprocessConfig,
    device: &B::Device,
) -> Result<(Tensor<B, 4>, PreprocessMeta)> {
    let width = source.width();
    let height = source.height();
    let format = source.pixel_format();
    let data = source.pixel_data();

    let image = match format {
        PixelFormat::Rgb => image::RgbImage::from_raw(width, height, data.to_vec())
            .map(DynamicImage::ImageRgb8)
            .ok_or_else(|| anyhow::anyhow!("failed to construct RGB image"))?,
        PixelFormat::Rgba => image::RgbaImage::from_raw(width, height, data.to_vec())
            .map(DynamicImage::ImageRgba8)
            .ok_or_else(|| anyhow::anyhow!("failed to construct RGBA image"))?,
        PixelFormat::Bgr => {
            let mut rgb = Vec::with_capacity(data.len());
            for chunk in data.chunks_exact(3) {
                rgb.push(chunk[2]);
                rgb.push(chunk[1]);
                rgb.push(chunk[0]);
            }
            image::RgbImage::from_raw(width, height, rgb)
                .map(DynamicImage::ImageRgb8)
                .ok_or_else(|| anyhow::anyhow!("failed to construct RGB image from BGR"))?
        }
        PixelFormat::Bgra => {
            let mut rgba = Vec::with_capacity(data.len());
            for chunk in data.chunks_exact(4) {
                rgba.push(chunk[2]);
                rgba.push(chunk[1]);
                rgba.push(chunk[0]);
                rgba.push(chunk[3]);
            }
            image::RgbaImage::from_raw(width, height, rgba)
                .map(DynamicImage::ImageRgba8)
                .ok_or_else(|| anyhow::anyhow!("failed to construct RGBA image from BGRA"))?
        }
        PixelFormat::Gray => image::GrayImage::from_raw(width, height, data.to_vec())
            .map(DynamicImage::ImageLuma8)
            .ok_or_else(|| anyhow::anyhow!("failed to construct grayscale image"))?,
    };

    crate::preprocessing::preprocess_image_with_config(&image, config, device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray;

    #[test]
    fn raw_rgb_get_rgb_reads_in_order() {
        let data: Vec<u8> = vec![
            255, 0, 0, // red
            0, 255, 0, // green
            0, 0, 255, // blue
            255, 255, 0, // yellow
        ];
        let raw = RawImageData::new(&data, 2, 2, PixelFormat::Rgb);
        assert_eq!(raw.get_rgb(0, 0), (255, 0, 0));
        assert_eq!(raw.get_rgb(1, 0), (0, 255, 0));
        assert_eq!(raw.get_rgb(0, 1), (0, 0, 255));
        assert_eq!(raw.get_rgb(1, 1), (255, 255, 0));
    }

    #[test]
    fn raw_bgr_swaps_to_rgb() {
        let data: Vec<u8> = vec![
            255, 0, 0, // BGR(255,0,0) → RGB(0,0,255)
            0, 255, 0, // green stays green
        ];
        let raw = RawImageData::new(&data, 2, 1, PixelFormat::Bgr);
        assert_eq!(raw.get_rgb(0, 0), (0, 0, 255));
        assert_eq!(raw.get_rgb(1, 0), (0, 255, 0));
    }

    #[test]
    fn preprocess_from_source_yields_640() {
        let device = Default::default();
        let mut data = Vec::with_capacity(64 * 48 * 3);
        for y in 0..48 {
            for x in 0..64 {
                data.push(((x * 4) % 256) as u8);
                data.push(((y * 5) % 256) as u8);
                data.push(128);
            }
        }
        let raw = RawImageData::new(&data, 64, 48, PixelFormat::Rgb);
        let config = PreprocessConfig::default();
        let (tensor, meta) =
            preprocess_from_source::<TestBackend, _>(&raw, &config, &device).unwrap();
        assert_eq!(tensor.dims(), [1, 3, 640, 640]);
        assert_eq!(meta.original_size.width as u32, 64);
        assert_eq!(meta.original_size.height as u32, 48);
    }
}
