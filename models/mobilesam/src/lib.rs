//! MobileSAM (Segment Anything, SAM-1 / TinyViT), imported from ONNX via
//! `burn-onnx` — **pure Burn, no ort**. Encoder + prompt/mask decoder are
//! generated Burn modules; this module adds the runtime pipeline.
//!
//! - Encoder: `images[1,3,1024,1024]` → `embeddings[1,256,64,64]`
//! - Decoder: `image_embeddings, point_coords[1,N,2], point_labels[1,N],
//!   mask_input[1,1,256,256], has_mask_input[1], orig_im_size[2]`
//!   → `(masks[1,M,H,W], iou[1,M], low_res[1,M,256,256])`

// burn-onnx generated code uses `alloc::vec`.
extern crate alloc;

use burn::tensor::backend::Backend;
use burn::tensor::Tensor;
use image::{imageops::FilterType, RgbaImage};

#[cfg(encoder_available)]
pub mod encoder {
    include!(concat!(env!("OUT_DIR"), "/model/encoder/mobilesam_encoder.rs"));
}

#[cfg(decoder_available)]
pub mod decoder {
    include!(concat!(env!("OUT_DIR"), "/model/decoder/mobilesam_decoder.rs"));
}

/// SAM input size (longest side) and ImageNet normalization (×255 scale).
const SAM_INPUT: u32 = 1024;
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];

/// A single prompt point in original-image pixel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    /// true = foreground, false = background.
    pub positive: bool,
}

/// A binary segmentation mask in original-image pixel space (row-major, 0/255).
#[derive(Clone, Debug)]
pub struct Mask {
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub iou: f32,
}

/// MobileSAM: image encoder + prompt/mask decoder on a Burn backend.
pub struct MobileSam<B: Backend> {
    encoder: encoder::Model<B>,
    decoder: decoder::Model<B>,
    device: B::Device,
}

impl<B: Backend> MobileSam<B> {
    /// Load encoder + decoder weights (from the build-time `.bpk`s) onto `device`.
    pub fn new(device: &B::Device) -> Self {
        let encoder = encoder::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/encoder/mobilesam_encoder.bpk"),
            device,
        );
        let decoder = decoder::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/decoder/mobilesam_decoder.bpk"),
            device,
        );
        Self {
            encoder,
            decoder,
            device: device.clone(),
        }
    }

    /// Encode an RGBA8 frame into image embeddings (the expensive, reusable step).
    pub fn encode(&self, rgba: &[u8], width: u32, height: u32) -> Tensor<B, 4> {
        let input = preprocess::<B>(rgba, width, height, &self.device);
        self.encoder.forward(input)
    }

    /// Decode a mask from embeddings + prompt points. `orig_w/h` is the frame size
    /// the returned mask is sized to.
    pub fn decode(
        &self,
        embeddings: Tensor<B, 4>,
        points: &[Point],
        orig_w: u32,
        orig_h: u32,
    ) -> Option<Mask> {
        if points.is_empty() {
            return None;
        }
        // SAM coords are in the 1024-resized space. Our frames are square here, but
        // handle the general longest-side scale.
        let scale = SAM_INPUT as f32 / orig_w.max(orig_h) as f32;

        // Build point_coords[1,N+1,2] and point_labels[1,N+1] with a padding point
        // ([0,0], label -1) as the SAM ONNX (no-box) convention requires.
        let mut coords: Vec<f32> = Vec::with_capacity((points.len() + 1) * 2);
        let mut labels: Vec<f32> = Vec::with_capacity(points.len() + 1);
        for p in points {
            coords.push(p.x * scale);
            coords.push(p.y * scale);
            labels.push(if p.positive { 1.0 } else { 0.0 });
        }
        coords.push(0.0);
        coords.push(0.0);
        labels.push(-1.0);
        let n = labels.len();

        let point_coords =
            Tensor::<B, 1>::from_floats(coords.as_slice(), &self.device).reshape([1, n, 2]);
        let point_labels =
            Tensor::<B, 1>::from_floats(labels.as_slice(), &self.device).reshape([1, n]);
        let mask_input = Tensor::<B, 4>::zeros([1, 1, 256, 256], &self.device);
        let has_mask_input = Tensor::<B, 1>::from_floats([0.0], &self.device);
        let orig_im_size =
            Tensor::<B, 1>::from_floats([orig_h as f32, orig_w as f32], &self.device);

        let (masks, iou, _low) = self.decoder.forward(
            embeddings,
            point_coords,
            point_labels,
            mask_input,
            has_mask_input,
            orig_im_size,
        );

        Some(postprocess(masks, iou, orig_w, orig_h))
    }

    /// One-shot: encode the frame and decode a mask for the given points.
    pub fn segment(&self, rgba: &[u8], width: u32, height: u32, points: &[Point]) -> Option<Mask> {
        let emb = self.encode(rgba, width, height);
        self.decode(emb, points, width, height)
    }
}

/// RGBA8 frame → SAM-normalized `[1,3,1024,1024]` tensor (CPU resize + normalize).
fn preprocess<B: Backend>(rgba: &[u8], width: u32, height: u32, device: &B::Device) -> Tensor<B, 4> {
    let img = RgbaImage::from_raw(width, height, rgba.to_vec())
        .expect("rgba buffer matches width*height*4");
    // Longest side → 1024. Frames here are square, so this fills 1024×1024.
    let resized = image::DynamicImage::ImageRgba8(img)
        .resize_exact(SAM_INPUT, SAM_INPUT, FilterType::Triangle)
        .to_rgb8();

    let (w, h) = (SAM_INPUT as usize, SAM_INPUT as usize);
    let mut data = vec![0.0f32; 3 * h * w];
    for y in 0..h {
        for x in 0..w {
            let px = resized.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                data[c * h * w + y * w + x] = (px[c] as f32 - MEAN[c]) / STD[c];
            }
        }
    }
    Tensor::<B, 1>::from_floats(data.as_slice(), device).reshape([1, 3, h, w])
}

/// Pick the highest-IoU mask, threshold logits at 0 → binary mask at orig size.
fn postprocess<B: Backend>(
    masks: Tensor<B, 4>,
    iou: Tensor<B, 2>,
    orig_w: u32,
    orig_h: u32,
) -> Mask {
    let [_, m, mh, mw] = masks.dims();

    // Best mask index by IoU.
    let iou_v: Vec<f32> = iou.into_data().to_vec().unwrap();
    let best = iou_v
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
        .min(m.saturating_sub(1));
    let best_iou = iou_v.get(best).copied().unwrap_or(0.0);

    // Extract that mask's logits, threshold > 0 (sigmoid > 0.5).
    let logits: Vec<f32> = masks
        .slice([0..1, best..best + 1, 0..mh, 0..mw])
        .into_data()
        .to_vec()
        .unwrap();

    // The decoder already resized masks to orig_im_size, so mh==orig_h, mw==orig_w.
    let mut out = vec![0u8; mw * mh];
    for (i, &l) in logits.iter().enumerate().take(mw * mh) {
        out[i] = if l > 0.0 { 255 } else { 0 };
    }

    let _ = (orig_w, orig_h);
    Mask {
        data: out,
        width: mw as u32,
        height: mh as u32,
        iou: best_iou,
    }
}
