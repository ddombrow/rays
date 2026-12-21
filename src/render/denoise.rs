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

/// Prefilter an auxiliary guide buffer (`"albedo"` or `"normal"`) in place
/// using OIDN's dedicated auxiliary prefilter model (binding only the guide
/// and `"output"`, with no `"color"` image). Running the LDR `"color"` filter
/// on normals would clamp negative components to zero.
fn prefilter(
    device: &oidn::Device,
    kind: &std::ffi::CStr,
    buf: &mut oidn::Buffer,
    w: usize,
    h: usize,
) -> Result<(), String> {
    use oidn::sys::*;
    let what = kind.to_str().unwrap_or("guide");
    unsafe {
        let filter = oidnNewFilter(device.raw(), c"RT".as_ptr());
        if filter.is_null() {
            device.get_error().map_err(err(what))?;
            return Err(format!("denoiser ({what}): could not create filter"));
        }
        let f3 = OIDNFormat_OIDN_FORMAT_FLOAT3;
        oidnSetFilterImage(filter, kind.as_ptr(), buf.raw(), f3, w, h, 0, 0, 0);
        oidnSetFilterImage(filter, c"output".as_ptr(), buf.raw(), f3, w, h, 0, 0, 0);
        oidnCommitFilter(filter);
        oidnExecuteFilter(filter);
        oidnReleaseFilter(filter);
    }
    device.get_error().map_err(err(what))
}

/// The main pass, through OIDN's C API: the `oidn` crate (2.5.1) sets its
/// `clean_aux` option under the name "clean_aux", but OIDN's parameter is
/// "cleanAux", so through the crate the guides would count as noisy.
/// Images go through OIDN buffers, which GPU devices need.
fn beauty(
    device: &oidn::Device,
    color: &[f32],
    guides: Option<[&oidn::Buffer; 2]>,
    out: &mut [f32],
    w: usize,
    h: usize,
) -> Result<(), String> {
    use oidn::sys::*;
    assert_eq!(color.len(), w * h * 3);
    assert_eq!(out.len(), w * h * 3);
    let color_buf = device.create_buffer(color).map_err(err("color buffer"))?;
    let out_buf = device.create_buffer(out).map_err(err("output buffer"))?;
    unsafe {
        let filter = oidnNewFilter(device.raw(), c"RT".as_ptr());
        if filter.is_null() {
            device.get_error().map_err(err("filter"))?;
            return Err("denoiser (filter): could not create".into());
        }
        let f3 = OIDNFormat_OIDN_FORMAT_FLOAT3;
        oidnSetFilterImage(filter, c"color".as_ptr(), color_buf.raw(), f3, w, h, 0, 0, 0);
        oidnSetFilterImage(filter, c"output".as_ptr(), out_buf.raw(), f3, w, h, 0, 0, 0);
        if let Some([albedo, normal]) = guides {
            oidnSetFilterImage(filter, c"albedo".as_ptr(), albedo.raw(), f3, w, h, 0, 0, 0);
            oidnSetFilterImage(filter, c"normal".as_ptr(), normal.raw(), f3, w, h, 0, 0, 0);
        }
        oidnSetFilterBool(filter, c"hdr".as_ptr(), true);
        oidnSetFilterBool(filter, c"cleanAux".as_ptr(), guides.is_some());
        oidnCommitFilter(filter);
        oidnExecuteFilter(filter);
        oidnReleaseFilter(filter);
    }
    device.get_error().map_err(err("color"))?;
    out_buf.read_to_slice(out).map_err(err("output"))
}

/// Name of the physical device `device` runs on, e.g. "Intel(R) Arc(TM)
/// A750 Graphics". OIDN reports only the device's type, so this is the
/// first physical device of that type: the one OIDN picks by default.
fn device_name(device: &oidn::Device) -> String {
    use oidn::sys::*;
    use std::ffi::CStr;
    unsafe {
        let ty = oidnGetDeviceInt(device.raw(), c"type".as_ptr());
        for id in 0..oidnGetNumPhysicalDevices() {
            if oidnGetPhysicalDeviceInt(id, c"type".as_ptr()) == ty {
                let name = oidnGetPhysicalDeviceString(id, c"name".as_ptr());
                if !name.is_null() {
                    return CStr::from_ptr(name).to_string_lossy().trim().to_string();
                }
            }
        }
    }
    "unknown device".into()
}

/// Denoise `img.pixels` in place, guided by `img.albedo` and `img.normal`
/// unless those are empty (an image from elsewhere: color only). Returns
/// the name of the device it ran on.
pub fn denoise(img: &mut Image) -> Result<String, String> {
    let (w, h) = (img.width as usize, img.height as usize);
    if w == 0 || h == 0 || img.pixels.len() != w * h {
        return Err("denoiser: empty or mismatched image".into());
    }
    let color = padded(&img.pixels, w, h);
    let (pw, ph) = (w + 2 * PAD, h + 2 * PAD);
    let mut out = vec![0f32; color.len()];

    let device = oidn::Device::new().map_err(err("device"))?;

    if img.albedo.len() != w * h || img.normal.len() != w * h {
        beauty(&device, &color, None, &mut out, pw, ph)?;
    } else {
        let albedo = padded(&img.albedo, w, h);
        let normal = padded(&img.normal, w, h);
        let mut albedo_buf = device.create_buffer(&albedo).map_err(err("albedo buffer"))?;
        let mut normal_buf = device.create_buffer(&normal).map_err(err("normal buffer"))?;
        // 1. prefilter the guides on device with OIDN's auxiliary models
        prefilter(&device, c"albedo", &mut albedo_buf, pw, ph)?;
        prefilter(&device, c"normal", &mut normal_buf, pw, ph)?;
        // 2. the beauty pass, with clean guides
        beauty(&device, &color, Some([&albedo_buf, &normal_buf]), &mut out, pw, ph)?;
    }
    if let Err(e) = device.get_error() {
        return Err(format!("denoiser: {e:?}"));
    }
    for y in 0..h {
        for x in 0..w {
            let i = ((y + PAD) * pw + x + PAD) * 3;
            img.pixels[y * w + x] = DVec3::new(out[i] as f64, out[i + 1] as f64, out[i + 2] as f64);
        }
    }
    Ok(device_name(&device))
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
        // and without guides (an image from another renderer)
        img.albedo.clear();
        img.normal.clear();
        denoise(&mut img).unwrap();
        for p in &img.pixels {
            assert!((*p - c).abs().max_element() < 0.02, "{p:?}");
        }
    }

    #[test]
    fn normal_prefilter_preserves_negative_components() {
        let (w, h) = (16, 16);
        let (pw, ph) = (w + 2 * PAD, h + 2 * PAD);
        let device = oidn::Device::new().unwrap();
        for dir in [DVec3::NEG_X, DVec3::NEG_Y, DVec3::NEG_Z, DVec3::new(-0.6, -0.8, 0.0)] {
            let normal = padded(&vec![dir; w * h], w, h);
            let mut buf = device.create_buffer(&normal).unwrap();
            prefilter(&device, c"normal", &mut buf, pw, ph).unwrap();
            let mut out = vec![0f32; normal.len()];
            buf.read_to_slice(&mut out).unwrap();
            let i = ((h / 2 + PAD) * pw + (w / 2 + PAD)) * 3;
            let got = DVec3::new(out[i] as f64, out[i + 1] as f64, out[i + 2] as f64);
            assert!((got - dir).length() < 0.05, "dir {dir:?} became {got:?}");
        }
    }
}
