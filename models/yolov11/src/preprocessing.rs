//! Image → tensor preprocessing for YOLO inference.
//!
//! Letterboxes the input to the model's square input size, normalizes
//! to `0..=1`, and lays bytes out in NCHW order. Returns the tensor
//! plus a [`PreprocessMeta`] that `postprocessing` uses to map
//! detections back to the original image's coordinate space.

use anyhow::Result;
use burn::tensor::{Tensor, TensorData, backend::Backend};
use image::{DynamicImage, ImageBuffer, Rgb, imageops::FilterType};

use crate::geometry::PreprocessMeta;

/// YOLO preprocessing knobs.
#[derive(Debug, Clone)]
pub struct PreprocessConfig {
    /// Target input size `(width, height)`. YOLO expects 640×640.
    pub input_size: (u32, u32),
    /// Letterbox to keep aspect ratio (vs. plain resize).
    pub letterbox: bool,
    /// Letterbox fill colour, normalized 0..=1.
    pub letterbox_color: f32,
    /// Scale pixel values to 0..=1 during channel split.
    pub normalize: bool,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            input_size: (640, 640),
            letterbox: true,
            letterbox_color: 0.5,
            normalize: true,
        }
    }
}

/// Default preprocessing — letterbox + normalize at 640×640.
pub fn preprocess_image<B: Backend>(
    image: &DynamicImage,
    device: &B::Device,
) -> Result<(Tensor<B, 4>, PreprocessMeta)> {
    preprocess_image_with_config(image, &PreprocessConfig::default(), device)
}

/// Preprocess with a custom config.
pub fn preprocess_image_with_config<B: Backend>(
    image: &DynamicImage,
    config: &PreprocessConfig,
    device: &B::Device,
) -> Result<(Tensor<B, 4>, PreprocessMeta)> {
    let (target_width, target_height) = config.input_size;
    let original_size = (image.width(), image.height());

    let (processed_image, meta) = if config.letterbox {
        letterbox_resize(image, target_width, target_height, config.letterbox_color)
    } else {
        let resized = image.resize_exact(target_width, target_height, FilterType::Lanczos3);
        let meta = PreprocessMeta::resize(
            original_size.0,
            original_size.1,
            target_width,
            target_height,
        );
        (resized, meta)
    };

    let rgb_image = processed_image.to_rgb8();
    let tensor = rgb_to_tensor(&rgb_image, config.normalize, device)?;
    Ok((tensor, meta))
}

fn letterbox_resize(
    image: &DynamicImage,
    target_width: u32,
    target_height: u32,
    fill_value: f32,
) -> (DynamicImage, PreprocessMeta) {
    let original_size = (image.width(), image.height());

    let scale_x = target_width as f32 / original_size.0 as f32;
    let scale_y = target_height as f32 / original_size.1 as f32;
    let scale = scale_x.min(scale_y);

    let new_width = (original_size.0 as f32 * scale).round() as u32;
    let new_height = (original_size.1 as f32 * scale).round() as u32;

    let pad_x = target_width - new_width;
    let pad_y = target_height - new_height;
    let offset_x = pad_x / 2;
    let offset_y = pad_y / 2;

    let resized = image.resize_exact(new_width, new_height, FilterType::Lanczos3);

    let fill_pixel = (fill_value * 255.0).round() as u8;
    let mut canvas: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(target_width, target_height, Rgb([fill_pixel; 3]));

    let rgb_resized = resized.to_rgb8();
    for y in 0..new_height {
        for x in 0..new_width {
            let pixel = rgb_resized.get_pixel(x, y);
            canvas.put_pixel(x + offset_x, y + offset_y, *pixel);
        }
    }

    let meta = PreprocessMeta::letterbox(
        original_size.0,
        original_size.1,
        target_width,
        target_height,
    );
    (DynamicImage::ImageRgb8(canvas), meta)
}

fn rgb_to_tensor<B: Backend>(
    rgb_image: &ImageBuffer<Rgb<u8>, Vec<u8>>,
    normalize: bool,
    device: &B::Device,
) -> Result<Tensor<B, 4>> {
    let (width, height) = rgb_image.dimensions();
    let size = (width * height) as usize;

    let mut r_channel = Vec::with_capacity(size);
    let mut g_channel = Vec::with_capacity(size);
    let mut b_channel = Vec::with_capacity(size);

    let factor = if normalize { 255.0 } else { 1.0 };
    for pixel in rgb_image.pixels() {
        r_channel.push(pixel[0] as f32 / factor);
        g_channel.push(pixel[1] as f32 / factor);
        b_channel.push(pixel[2] as f32 / factor);
    }

    let mut pixel_data = Vec::with_capacity(size * 3);
    pixel_data.extend(r_channel);
    pixel_data.extend(g_channel);
    pixel_data.extend(b_channel);

    let data = TensorData::new(pixel_data, [1, 3, height as usize, width as usize]);
    Ok(Tensor::from_data(data, device))
}

/// Preprocess a batch of images. Stacks individual tensors along the
/// batch dimension and returns one [`PreprocessMeta`] per input.
pub fn preprocess_batch<B: Backend>(
    images: &[DynamicImage],
    device: &B::Device,
) -> Result<(Tensor<B, 4>, Vec<PreprocessMeta>)> {
    preprocess_batch_with_config(images, &PreprocessConfig::default(), device)
}

pub fn preprocess_batch_with_config<B: Backend>(
    images: &[DynamicImage],
    config: &PreprocessConfig,
    device: &B::Device,
) -> Result<(Tensor<B, 4>, Vec<PreprocessMeta>)> {
    let mut tensors = Vec::with_capacity(images.len());
    let mut metas = Vec::with_capacity(images.len());

    for image in images {
        let (tensor, meta) = preprocess_image_with_config(image, config, device)?;
        tensors.push(tensor);
        metas.push(meta);
    }

    let batch_tensor = Tensor::cat(tensors, 0);
    Ok((batch_tensor, metas))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;
    use image::RgbImage;

    type TestBackend = NdArray;

    fn create_test_image(width: u32, height: u32) -> DynamicImage {
        let mut image = RgbImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let r = ((x * 255) / width.max(1)) as u8;
                let g = ((y * 255) / height.max(1)) as u8;
                image.put_pixel(x, y, Rgb([r, g, 128]));
            }
        }
        DynamicImage::ImageRgb8(image)
    }

    #[test]
    fn default_config_is_640_letterbox_normalized() {
        let config = PreprocessConfig::default();
        assert_eq!(config.input_size, (640, 640));
        assert!(config.letterbox);
        assert!(config.normalize);
    }

    #[test]
    fn preprocess_square_image_yields_640() {
        let device = Default::default();
        let image = create_test_image(640, 640);
        let (tensor, meta) = preprocess_image::<TestBackend>(&image, &device).unwrap();
        assert_eq!(tensor.dims(), [1, 3, 640, 640]);
        assert_eq!(meta.original_size.width as u32, 640);
    }

    #[test]
    fn preprocess_landscape_letterboxes() {
        let device = Default::default();
        let image = create_test_image(1280, 720);
        let (tensor, meta) = preprocess_image::<TestBackend>(&image, &device).unwrap();
        assert_eq!(tensor.dims(), [1, 3, 640, 640]);
        assert!(meta.letterbox.is_some());
    }

    #[test]
    fn preprocess_portrait_letterboxes() {
        let device = Default::default();
        let image = create_test_image(480, 854);
        let (tensor, meta) = preprocess_image::<TestBackend>(&image, &device).unwrap();
        assert_eq!(tensor.dims(), [1, 3, 640, 640]);
        assert!(meta.letterbox.is_some());
    }

    #[test]
    fn batch_preprocess_stacks() {
        let device = Default::default();
        let images = vec![
            create_test_image(800, 600),
            create_test_image(1024, 768),
            create_test_image(640, 640),
        ];
        let (tensor, metas) = preprocess_batch::<TestBackend>(&images, &device).unwrap();
        assert_eq!(tensor.dims(), [3, 3, 640, 640]);
        assert_eq!(metas.len(), 3);
    }

    #[test]
    fn no_letterbox_path_still_yields_640() {
        let device = Default::default();
        let image = create_test_image(800, 600);
        let config = PreprocessConfig {
            letterbox: false,
            ..Default::default()
        };
        let (tensor, _meta) =
            preprocess_image_with_config::<TestBackend>(&image, &config, &device).unwrap();
        assert_eq!(tensor.dims(), [1, 3, 640, 640]);
    }
}
