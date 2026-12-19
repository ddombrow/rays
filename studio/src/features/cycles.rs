//! Rendering with Blender's Cycles, for reference: the scene goes out as
//! USD (`rays::usd`) and Cycles' standalone renderer reads it through its
//! Hydra delegate. Cycles is found through `RAYS_CYCLES` (the `cycles`
//! binary) or as `cycles` on the PATH.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rays::glam::DVec3;
use rays::render::Image;
use rays::scene::Scene;

/// The `cycles` binary, if there is one.
pub fn binary() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("RAYS_CYCLES") {
        let p = PathBuf::from(p);
        return p.is_file().then_some(p);
    }
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join("cycles")).find(|p| p.is_file())
}

/// Render `scene` with Cycles. `progress(done, total)` follows its samples.
/// Ok(None) if cancelled.
pub fn render(scene: &Scene, base: &Path, progress: impl Fn(u32, u32), cancel: &AtomicBool) -> Result<Option<Image>, String> {
    let bin = binary().ok_or("Cycles not found: set RAYS_CYCLES to the `cycles` binary")?;
    let dir = tempdir()?;
    let result = run(&bin, &dir, scene, base, progress, cancel);
    let _ = std::fs::remove_dir_all(&dir);
    result
}

fn tempdir() -> Result<PathBuf, String> {
    use std::sync::atomic::AtomicU64;
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("rays-cycles-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).map_err(|e| format!("can't make {}: {e}", dir.display()))?;
    Ok(dir)
}

fn run(bin: &Path, dir: &Path, scene: &Scene, base: &Path, progress: impl Fn(u32, u32), cancel: &AtomicBool) -> Result<Option<Image>, String> {
    let s = &scene.settings;
    let usd = dir.join("scene.usdc");
    rays::usd::export(scene, base, &usd)?;
    let exr = dir.join("out.exr");
    let mut child = Command::new(bin)
        .arg("--background")
        .args(["--samples", &s.samples.max(1).to_string()])
        .args(["--width", &s.width.to_string(), "--height", &s.height.to_string()])
        .arg("--output")
        .arg(&exr)
        .arg(&usd)
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("can't run {}: {e}", bin.display()))?;

    // Progress lines end in \r: "Progress 01.56   Sample 1/64".
    let mut stdout = child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel::<(u32, u32)>();
    let reader = std::thread::spawn(move || {
        let (mut buf, mut line) = ([0u8; 4096], Vec::new());
        while let Ok(n) = stdout.read(&mut buf) {
            if n == 0 {
                break;
            }
            for &b in &buf[..n] {
                if b == b'\r' || b == b'\n' {
                    if let Some(p) = parse_sample(&String::from_utf8_lossy(&line)) {
                        let _ = tx.send(p);
                    }
                    line.clear();
                } else {
                    line.push(b);
                }
            }
        }
    });

    let status = loop {
        while let Ok((done, total)) = rx.try_recv() {
            progress(done, total);
        }
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = reader.join();
            return Ok(None);
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return Err(format!("Cycles: {e}")),
        }
    };
    let _ = reader.join();
    if !status.success() || !exr.is_file() {
        return Err(format!("Cycles failed ({status})"));
    }
    let img = image::open(&exr).map_err(|e| format!("can't read Cycles' image: {e}"))?.to_rgb32f();
    let (w, h) = img.dimensions();
    let pixels = img.pixels().map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)).collect();
    // no guides: Cycles' standalone writes only the combined pass
    Ok(Some(Image { width: w, height: h, pixels, avg_samples: s.samples as f64, albedo: vec![], normal: vec![] }))
}

/// "Progress 01.56   Sample 1/64" → (1, 64).
fn parse_sample(line: &str) -> Option<(u32, u32)> {
    let rest = line.split("Sample ").nth(1)?;
    let (a, b) = rest.split_whitespace().next()?.split_once('/')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_progress_lines() {
        assert_eq!(parse_sample("Progress 01.56   Sample 1/64          "), Some((1, 64)));
        assert_eq!(parse_sample("Progress 00.00   Updating Scene"), None);
    }
}
