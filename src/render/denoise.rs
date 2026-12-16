//! Denoising with Intel Open Image Denoise, guided by albedo and normals.
//!
//! Follows OIDN's recommended high-quality workflow: the guide images are
//! themselves noisy (depth of field, glass, sub-pixel texture), so they are
//! denoised first and the main pass is told they are clean. Without this,
//! the denoiser mistakes guide noise for detail and preserves it.

use glam::DVec3;

use super::Image;

/// Border added on every side (edge pixels repeated) so the denoiser's
/// own edge handling falls outside the real image.
const PAD: usize = 8;

/// Flatten to f32 RGB with a clamp-to-edge border of `PAD` pixels.
fn padded(v: &[DVec3], w: usize, h: usize) -> Vec<f32> {
    let (pw, ph) = (w + 2 * PAD, h + 2 * PAD);
    let mut out = Vec::with_capacity(pw * ph * 3);
    for y in 0..ph {
        let sy = y.saturating_sub(PAD).min(h - 1);
        for x in 0..pw {
            let p = v[sy * w + x.saturating_sub(PAD).min(w - 1)];
            out.extend([p.x as f32, p.y as f32, p.z as f32]);
        }
    }
    out
}

fn err(what: &str) -> impl Fn(oidn::Error) -> String + '_ {
    move |e| format!("denoiser ({what}): {e:?}")
}

/// Denoise `img.pixels` in place.
pub fn denoise(img: &mut Image) -> Result<(), String> {
    let (w, h) = (img.width as usize, img.height as usize);
    let color = padded(&img.pixels, w, h);
    let mut albedo = padded(&img.albedo, w, h);
    let mut normal = padded(&img.normal, w, h);
    let (pw, ph) = (w + 2 * PAD, h + 2 * PAD);
    let mut out = vec![0f32; color.len()];

    let device = oidn::Device::new().map_err(err("device"))?;

    // 1. prefilter the guides (each denoised on its own)
    oidn::RayTracing::try_new(&device)
        .map_err(err("albedo filter"))?
        .image_dimensions(pw, ph)
        .filter_in_place(&mut albedo)
        .map_err(err("albedo"))?;
    oidn::RayTracing::try_new(&device)
        .map_err(err("normal filter"))?
        .image_dimensions(pw, ph)
        .filter_in_place(&mut normal)
        .map_err(err("normal"))?;

    // 2. the beauty pass, with clean guides
    oidn::RayTracing::try_new(&device)
        .map_err(err("filter"))?
        .hdr(true)
        .clean_aux(true)
        .image_dimensions(pw, ph)
        .albedo_normal(&albedo, &normal)
        .filter(&color, &mut out)
        .map_err(err("color"))?;
    if let Err(e) = device.get_error() {
        return Err(format!("denoiser: {e:?}"));
    }
    for y in 0..h {
        for x in 0..w {
            let i = ((y + PAD) * pw + x + PAD) * 3;
            img.pixels[y * w + x] = DVec3::new(out[i] as f64, out[i + 1] as f64, out[i + 2] as f64);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_image_stays_flat() {
        let n = 16 * 16;
        let c = DVec3::new(0.5, 0.25, 0.125);
        let mut img = Image {
            width: 16,
            height: 16,
            pixels: vec![c; n],
            avg_samples: 1.0,
            albedo: vec![DVec3::splat(0.8); n],
            normal: vec![DVec3::Y; n],
        };
        denoise(&mut img).unwrap();
        for p in &img.pixels {
            assert!((*p - c).abs().max_element() < 0.02, "{p:?}");
        }
    }
}
