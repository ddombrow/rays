//! Image textures for runtime functions (`image(file, u, v)`).
//!
//! Sampling is Cycles' Image Texture node with Linear interpolation and
//! Repeat extension (`kernel/util/image.h`, Apache-2.0, Blender
//! Foundation), in f32 like Cycles: x = u · width, texel centres at
//! i + 0.5, wrapping per texel. v runs up: v = 0 is the image's bottom
//! row, as in Cycles and Blender. Values are the stored numbers (no color
//! space conversion; exports set the node to `data` (Non-Color) and channel-packed
//! alpha), so a color image gives the same sRGB numbers as a `#rrggbb`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Most texels in one image (8192 × 8192).
pub const MAX_TEXELS: u64 = 8192 * 8192;

/// A decoded image: RGBA, 0 to 1, rows from the bottom up.
#[derive(Debug)]
pub struct Texture {
    /// Where it was read from (absolute), for exports.
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    /// Row-major from the bottom row up.
    pub texels: Vec<[f32; 4]>,
    /// Each channel's lowest and highest value, for interval bounds.
    pub range: [(f32, f32); 4],
}

impl Texture {
    pub fn load(path: &Path) -> Result<Texture, String> {
        let img = image::open(path).map_err(|e| match &e {
            image::ImageError::IoError(io) if io.kind() == std::io::ErrorKind::NotFound => format!("can't find the image `{}`", path.display()),
            e => format!("can't read the image `{}`: {e}", path.display()),
        })?;
        let (width, height) = (img.width(), img.height());
        if width == 0 || height == 0 || width as u64 * height as u64 > MAX_TEXELS {
            return Err(format!("`{}` is {width}×{height} pixels; images can be at most 8192×8192", path.display()));
        }
        // 8-bit images as Cycles reads bytes (v / 255), deeper ones as 16 bits
        let texels: Vec<[f32; 4]> = match img.color() {
            image::ColorType::L8 | image::ColorType::La8 | image::ColorType::Rgb8 | image::ColorType::Rgba8 => {
                let rgba = img.to_rgba8();
                let mut t = Vec::with_capacity(rgba.len() / 4);
                for y in (0..height).rev() {
                    for x in 0..width {
                        t.push(rgba.get_pixel(x, y).0.map(|c| c as f32 * (1.0 / 255.0)));
                    }
                }
                t
            }
            _ => {
                let rgba = img.to_rgba16();
                let mut t = Vec::with_capacity(rgba.len() / 4);
                for y in (0..height).rev() {
                    for x in 0..width {
                        t.push(rgba.get_pixel(x, y).0.map(|c| c as f32 * (1.0 / 65535.0)));
                    }
                }
                t
            }
        };
        let mut range = [(f32::MAX, f32::MIN); 4];
        for t in &texels {
            for (r, &c) in range.iter_mut().zip(t) {
                *r = (r.0.min(c), r.1.max(c));
            }
        }
        let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        Ok(Texture { path, width, height, texels, range })
    }

    /// Channel `ch` (0..4: r, g, b, a) at (u, v), with its derivatives by u
    /// and v. Non-finite coordinates give 0.
    pub fn sample(&self, ch: usize, u: f64, v: f64) -> (f64, f64, f64) {
        if !(u.is_finite() && v.is_finite()) {
            return (0.0, 0.0, 0.0);
        }
        let (w, h) = (self.width as i64, self.height as i64);
        // Cycles: x = u · width in f32, then frac(x − 0.5)
        let frac = |x: f32| {
            let i = x.floor();
            (x - i, i as i64)
        };
        let (tx, ix) = frac(u as f32 * self.width as f32 - 0.5);
        let (ty, iy) = frac(v as f32 * self.height as f32 - 0.5);
        let (ix, iy) = (ix.rem_euclid(w), iy.rem_euclid(h));
        let (nix, niy) = ((ix + 1) % w, (iy + 1) % h);
        let at = |x: i64, y: i64| self.texels[(y * w + x) as usize][ch];
        let (a, b, c, d) = (at(ix, iy), at(nix, iy), at(ix, niy), at(nix, niy));
        let val = (1.0 - ty) * (1.0 - tx) * a + (1.0 - ty) * tx * b + ty * (1.0 - tx) * c + ty * tx * d;
        let (a, b, c, d, tx, ty) = (a as f64, b as f64, c as f64, d as f64, tx as f64, ty as f64);
        let du = ((1.0 - ty) * (b - a) + ty * (d - c)) * self.width as f64;
        let dv = ((1.0 - tx) * (c - a) + tx * (d - b)) * self.height as f64;
        (val as f64, du, dv)
    }
}

/// A shared texture in a runtime function; serialized as its path and
/// read again when deserialized.
#[derive(Debug, Clone)]
pub struct TexRef(pub Arc<Texture>);

impl PartialEq for TexRef {
    fn eq(&self, o: &TexRef) -> bool {
        Arc::ptr_eq(&self.0, &o.0) || self.0.path == o.0.path
    }
}

impl Serialize for TexRef {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.path.serialize(s)
    }
}

impl<'de> Deserialize<'de> for TexRef {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<TexRef, D::Error> {
        let path = PathBuf::deserialize(d)?;
        Texture::load(&path).map(|t| TexRef(Arc::new(t))).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checker() -> Texture {
        // 2×2: bottom row (0, 1), top row (1, 0) in red; alpha 1
        let texels = vec![[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]];
        Texture { path: PathBuf::new(), width: 2, height: 2, texels, range: [(0.0, 1.0), (0.0, 0.0), (0.0, 0.0), (1.0, 1.0)] }
    }

    #[test]
    fn samples_like_cycles_linear_repeat() {
        let t = checker();
        // texel centres hit exactly
        assert_eq!(t.sample(0, 0.25, 0.25).0, 0.0);
        assert_eq!(t.sample(0, 0.75, 0.25).0, 1.0);
        assert_eq!(t.sample(0, 0.25, 0.75).0, 1.0);
        // halfway between centres, and across the wrap at u = 0
        assert_eq!(t.sample(0, 0.5, 0.25).0, 0.5);
        assert_eq!(t.sample(0, 0.0, 0.25).0, 0.5);
        // repeats
        assert_eq!(t.sample(0, 1.75, -0.75).0, t.sample(0, 0.75, 0.25).0);
        // derivatives: red rises by 1 over half a unit of u; along v the
        // two columns change in opposite directions, blended 0.7 : 0.3
        let (_, du, dv) = t.sample(0, 0.4, 0.25);
        assert!((du - 2.0).abs() < 1e-6 && (dv - 0.8).abs() < 1e-6, "{du} {dv}");
        assert_eq!(t.sample(0, f64::NAN, 0.0).0, 0.0);
    }
}
