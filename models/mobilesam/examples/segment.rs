//! Verify the pure-Burn MobileSAM pipeline end-to-end on a real photo.
//!
//! Loads an image, center-crops to square, resizes to 640 (our probe-frame size),
//! runs `segment` with a foreground point, and writes the mask + an overlay so the
//! result can be eyeballed.
//!
//! Run: `cargo run -p mobilesam --example segment --release -- <img> <px> <py>`

use image::{GenericImageView, Rgba, RgbaImage};
use mobilesam::{MobileSam, Point};

#[cfg(feature = "wgpu")]
type B = burn::backend::wgpu::Wgpu;
#[cfg(not(feature = "wgpu"))]
type B = burn::backend::NdArray;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "../../assets/test_field.png".into());
    let frame: u32 = 640;

    // Load → center-crop square → resize to `frame`.
    let img = image::open(&path).expect("open image");
    let (w, h) = img.dimensions();
    let side = w.min(h);
    let cropped = img.crop_imm((w - side) / 2, (h - side) / 2, side, side);
    let square = cropped.resize_exact(frame, frame, image::imageops::FilterType::Triangle);
    let rgba = square.to_rgba8();

    // Foreground point (default: left-of-centre, where a person stands).
    let px: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(230.0);
    let py: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(330.0);
    let points = [Point { x: px, y: py, positive: true }];

    println!("loading MobileSAM (backend {})...", std::any::type_name::<B>());
    let sam = MobileSam::<B>::new(&Default::default());
    println!("segmenting at ({px}, {py})...");
    let t = std::time::Instant::now();
    let mask = sam
        .segment(rgba.as_raw(), frame, frame, &points)
        .expect("mask");
    println!(
        "mask {}x{}, iou={:.3}, fg fraction={:.1}%, {:?}",
        mask.width,
        mask.height,
        mask.iou,
        100.0 * mask.data.iter().filter(|&&v| v > 0).count() as f32 / mask.data.len() as f32,
        t.elapsed()
    );

    // Write mask + overlay (red over the frame where mask is set, + a marker dot).
    let mut overlay: RgbaImage = square.to_rgba8();
    for y in 0..frame {
        for x in 0..frame {
            if mask.data[(y * frame + x) as usize] > 0 {
                let p = overlay.get_pixel_mut(x, y);
                *p = Rgba([
                    (p[0] as u32 * 4 / 10 + 255 * 6 / 10) as u8,
                    (p[1] as u32 * 4 / 10) as u8,
                    (p[2] as u32 * 4 / 10) as u8,
                    255,
                ]);
            }
        }
    }
    for dy in -4i32..=4 {
        for dx in -4i32..=4 {
            let (mx, my) = (px as i32 + dx, py as i32 + dy);
            if mx >= 0 && my >= 0 && (mx as u32) < frame && (my as u32) < frame {
                overlay.put_pixel(mx as u32, my as u32, Rgba([0, 255, 0, 255]));
            }
        }
    }
    image::GrayImage::from_raw(mask.width, mask.height, mask.data.clone())
        .unwrap()
        .save("/tmp/mobilesam_mask.png")
        .unwrap();
    overlay.save("/tmp/mobilesam_overlay.png").unwrap();
    println!("wrote /tmp/mobilesam_mask.png and /tmp/mobilesam_overlay.png");
}
