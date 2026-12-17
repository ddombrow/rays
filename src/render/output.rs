//! Tone mapping and image output.

use glam::DVec3;
use std::path::Path;

use super::Image;

/// Khronos PBR Neutral tone mapper: keeps base colors faithful up to
/// ~0.8, then rolls highlights off smoothly toward white.
fn pbr_neutral(mut c: DVec3) -> DVec3 {
    const START: f64 = 0.8 - 0.04;
    const DESAT: f64 = 0.15;
    let x = c.min_element();
    let off = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    c -= DVec3::splat(off);
    let peak = c.max_element();
    if peak < START {
        return c;
    }
    let d = 1.0 - START;
    let new_peak = 1.0 - d * d / (peak + d - START);
    c *= new_peak / peak;
    let g = 1.0 - 1.0 / (DESAT * (peak - new_peak) + 1.0);
    c.lerp(DVec3::splat(new_peak), g)
}

fn linear_to_srgb(v: f64) -> f64 {
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

pub fn save_png(img: &Image, exposure: f64, path: &Path) -> Result<(), String> {
    let buf = to_rgb8(&img.pixels, img.width, exposure);
    image::save_buffer(path, &buf, img.width, img.height, image::ExtendedColorType::Rgb8)
        .map_err(|e| format!("can't write {}: {e}", path.display()))
}

/// Encode linear pixels as an in-memory PNG.
pub fn encode_png(pixels: &[DVec3], width: u32, height: u32, exposure: f64) -> Vec<u8> {
    use image::ImageEncoder;
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new_with_quality(&mut out, image::codecs::png::CompressionType::Fast, Default::default())
        .write_image(&to_rgb8(pixels, width, exposure), width, height, image::ExtendedColorType::Rgb8)
        .expect("PNG encoding into memory can't fail");
    out
}

/// Tone map and quantize linear pixels to 8-bit sRGB.
pub fn to_rgb8(pixels: &[DVec3], width: u32, exposure: f64) -> Vec<u8> {
    let scale = 2f64.powf(exposure);
    let mut buf = Vec::with_capacity(pixels.len() * 3);
    for (i, p) in pixels.iter().enumerate() {
        let c = pbr_neutral((*p * scale).max(DVec3::ZERO));
        // tiny ordered dither to avoid banding in smooth gradients
        let dither = ((i * 7 + (i / width as usize) * 3) % 8) as f64 / 8.0 - 0.5;
        for ch in [c.x, c.y, c.z] {
            let v = linear_to_srgb(ch.clamp(0.0, 1.0)) * 255.0 + dither * 0.5;
            buf.push(v.round().clamp(0.0, 255.0) as u8);
        }
    }
    buf
}
