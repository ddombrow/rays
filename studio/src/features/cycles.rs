//! Rendering with Blender's Cycles, for reference: the scene goes out as
//! USD (`rays::usd`) and Cycles' standalone renderer reads it through its
//! Hydra delegate. Cycles is found through `RAYS_CYCLES` (the `cycles`
//! binary) or as `cycles` on the PATH.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rays::glam::DVec3;
use rays::render::Image;
use rays::scene::Scene;

/// RAII temp directory removed on drop (including early error or panic).
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Result<Self, String> {
        static N: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..32 {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let seq = N.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("rays-cycles-{pid}-{nanos:x}-{seq}"));
            let mut b = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                b.mode(0o700);
            }
            match b.create(&dir) {
                Ok(()) => return Ok(TempDir(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("can't make temp dir: {e}")),
            }
        }
        Err("can't create a unique temp directory for Cycles".into())
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Ensures the Cycles child process is always killed and reaped on drop.
struct ChildGuard(Option<Child>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// The `cycles` binary, if there is one.
pub fn binary() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("RAYS_CYCLES") {
        let p = PathBuf::from(p);
        return p.is_file().then_some(p);
    }
    std::env::split_paths(&std::env::var_os("PATH")?)
        .filter(|d| !d.as_os_str().is_empty())
        .map(|d| d.join("cycles"))
        .find(|p| p.is_file())
}

/// Render `scene` with Cycles. `progress(done, total)` follows its samples.
/// Ok(None) if cancelled.
pub fn render(scene: &Scene, base: &Path, progress: impl Fn(u32, u32), cancel: &AtomicBool) -> Result<Option<Image>, String> {
    let bin = binary().ok_or("Cycles not found: set RAYS_CYCLES to the `cycles` binary")?;
    let dir = TempDir::new()?;
    run(&bin, &dir.0, scene, base, progress, cancel)
}

fn run(bin: &Path, dir: &Path, scene: &Scene, base: &Path, progress: impl Fn(u32, u32), cancel: &AtomicBool) -> Result<Option<Image>, String> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let s = &scene.settings;
    let usd = dir.join("scene.usdc");
    rays::usd::export(scene, base, &usd)?;
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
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
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("can't run {}: {e}", bin.display()))?;

    // Progress lines end in \r: "Progress 01.56   Sample 1/64".
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let mut guard = ChildGuard(Some(child));

    const MAX_LINE: usize = 4096;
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
                } else if line.len() < MAX_LINE {
                    line.push(b);
                }
            }
        }
    });
    let err_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.by_ref().take(4096).read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).trim().to_string()
    });

    let status = loop {
        while let Ok((done, total)) = rx.try_recv() {
            progress(done, total);
        }
        if cancel.load(Ordering::Relaxed) {
            drop(guard);
            let _ = reader.join();
            let _ = err_reader.join();
            return Ok(None);
        }
        match guard.0.as_mut().unwrap().try_wait() {
            Ok(Some(status)) => {
                guard.0 = None;
                break status;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => {
                drop(guard);
                let _ = reader.join();
                let _ = err_reader.join();
                return Err(format!("Cycles: {e}"));
            }
        }
    };
    let _ = reader.join();
    let err_out = err_reader.join().unwrap_or_default();
    if !status.success() || !exr.is_file() {
        return Err(if err_out.is_empty() {
            format!("Cycles failed ({status})")
        } else {
            format!("Cycles failed ({status}): {err_out}")
        });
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
