//! One render at a time, running on its own thread. The browser watches it
//! through `status()` updates and fetches the image as it fills in.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rays::gpu::GpuRenderer;
use rays::render::{self, Image, Renderer, output};
use rays::scene::Scene;
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use rays::glam::DVec3;

/// What renders: the exact CPU tracer, the GPU tracer (meshed), or Cycles
/// (through a USD export), for reference.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Engine {
    Cpu,
    Gpu,
    Cycles,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Idle,
    Rendering,
    Denoising,
    Done,
    Stopped,
    Failed,
}

/// What the browser sees of the current job.
#[derive(Clone, Serialize)]
pub struct Status {
    pub job: u64,
    pub state: State,
    pub file: Option<String>,
    pub width: u32,
    pub height: u32,
    /// Progress: rows finished (CPU) or samples (GPU, Cycles), out of `total`.
    pub done: u32,
    pub total: u32,
    /// What renders it: "CPU", the GPU's name, or "Cycles".
    pub device: String,
    pub seconds: f64,
    /// Changes whenever the image does.
    pub frame: u64,
    pub message: String,
}

struct Job {
    status: Status,
    pixels: Vec<DVec3>,
    exposure: f64,
    started: Instant,
    cancel: Arc<AtomicBool>,
}

pub struct Renders {
    job: Mutex<Job>,
    /// Serializes render execution so a new render waits for the previous
    /// job's GPU/CPU/Cycles work and PNG write to finish before starting.
    run_lock: Mutex<()>,
    changed: watch::Sender<u64>,
}

/// Where a finished render is written, if anywhere.
pub struct Output {
    pub png: PathBuf,
    pub shown_as: String,
}

impl Default for Renders {
    fn default() -> Self {
        let status = Status { job: 0, state: State::Idle, file: None, width: 0, height: 0, done: 0, total: 0, device: String::new(), seconds: 0.0, frame: 0, message: String::new() };
        let job = Job { status, pixels: Vec::new(), exposure: 0.0, started: Instant::now(), cancel: Arc::default() };
        Renders { job: Mutex::new(job), run_lock: Mutex::new(()), changed: watch::channel(0).0 }
    }
}

impl Renders {
    fn lock_job(&self) -> std::sync::MutexGuard<'_, Job> {
        self.job.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn status(&self) -> Status {
        let mut j = self.lock_job();
        if j.status.state == State::Rendering || j.status.state == State::Denoising {
            j.status.seconds = j.started.elapsed().as_secs_f64();
        }
        j.status.clone()
    }

    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.changed.subscribe()
    }

    /// The image so far as a PNG, or None before the first render (or if `job`
    /// does not match the current job).
    pub fn png(&self, job: Option<u64>) -> Option<Vec<u8>> {
        let (pixels, w, h, exposure) = {
            let j = self.lock_job();
            if let Some(id) = job
                && j.status.job != id
            {
                return None;
            }
            if j.status.width == 0 || j.status.height == 0 || j.pixels.len() != (j.status.width as usize * j.status.height as usize) {
                return None;
            }
            (j.pixels.clone(), j.status.width, j.status.height, j.exposure)
        };
        Some(output::encode_png(&pixels, w, h, exposure))
    }

    pub fn stop(&self) {
        self.lock_job().cancel.store(true, Ordering::Relaxed);
    }

    /// Stop whatever is running and start rendering `scene` with `engine`
    /// (the GPU falls back to the CPU when there is none with ray tracing).
    pub fn start(self: &Arc<Self>, scene: Scene, base: PathBuf, file: Option<String>, out: Option<Output>, engine: Engine) -> u64 {
        let cancel = Arc::new(AtomicBool::new(false));
        let (w, h) = (scene.settings.width, scene.settings.height);
        let id = {
            let mut j = self.lock_job();
            j.cancel.store(true, Ordering::Relaxed);
            let id = j.status.job + 1;
            let frame = j.status.frame + 1;
            // keep the old picture under the new one while it fills in,
            // if it is of the same scene
            if j.pixels.len() != (w * h) as usize || j.status.file != file {
                j.pixels = vec![DVec3::splat(0.02); (w * h) as usize];
            }
            j.status = Status { job: id, state: State::Rendering, file, width: w, height: h, done: 0, total: h, device: String::new(), seconds: 0.0, frame, message: String::new() };
            j.exposure = scene.settings.exposure;
            j.started = Instant::now();
            j.cancel = cancel.clone();
            id
        };
        self.bump();
        let me = self.clone();
        std::thread::spawn(move || {
            let _serial = me.run_lock.lock().unwrap_or_else(|e| e.into_inner());
            if cancel.load(Ordering::Relaxed) {
                me.finish(id, State::Stopped, String::new());
                return;
            }
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                me.run(id, scene, base, out, engine, &cancel);
            }));
            if res.is_err() {
                me.finish(id, State::Failed, "render panicked unexpectedly".into());
            }
        });
        id
    }

    fn bump(&self) {
        self.changed.send_modify(|v| *v += 1);
    }

    /// Update job metadata (without bumping `frame`, since pixels didn't change).
    fn update_status(&self, id: u64, f: impl FnOnce(&mut Job)) {
        let mut j = self.lock_job();
        if j.status.job == id {
            f(&mut j);
            drop(j);
            self.bump();
        }
    }

    /// Update pixels and bump `frame` so the browser fetches the new image.
    fn update_pixels(&self, id: u64, f: impl FnOnce(&mut Job)) {
        let mut j = self.lock_job();
        if j.status.job == id {
            f(&mut j);
            j.status.frame += 1;
            drop(j);
            self.bump();
        }
    }

    fn finish(&self, id: u64, state: State, message: String) {
        self.update_status(id, |j| {
            j.status.state = state;
            j.status.seconds = j.started.elapsed().as_secs_f64();
            j.status.message = message;
        });
    }

    fn run(&self, id: u64, scene: Scene, base: PathBuf, out: Option<Output>, engine: Engine, cancel: &AtomicBool) {
        let scene = match rays::displace::bake(scene) {
            Ok(s) => s,
            Err(e) => return self.finish(id, State::Failed, e),
        };
        let mut notes = Vec::new();
        let mut device = String::new();
        let rendered = match engine {
            Engine::Gpu => match self.render_gpu(id, &scene, &base, cancel) {
                Ok((r, dev)) => {
                    device = dev;
                    Some(r)
                }
                Err(e) => {
                    notes.push(format!("GPU unavailable ({e}), rendered on the CPU"));
                    None
                }
            },
            Engine::Cycles => match self.render_cycles(id, &scene, &base, cancel) {
                Ok(r) => {
                    device = "Cycles".into();
                    Some(r)
                }
                Err(e) => return self.finish(id, State::Failed, e),
            },
            Engine::Cpu => None,
        };
        let rendered = match rendered {
            Some(r) => r,
            None => {
                if cancel.load(Ordering::Relaxed) {
                    return self.finish(id, State::Stopped, String::new());
                }
                device = "CPU".into();
                match self.render_cpu(id, &scene, &base, cancel) {
                    Ok(r) => r,
                    Err(e) => return self.finish(id, State::Failed, e),
                }
            }
        };
        let Some(mut img) = rendered else {
            return self.finish(id, State::Stopped, String::new());
        };
        if cancel.load(Ordering::Relaxed) {
            return self.finish(id, State::Stopped, String::new());
        }
        notes.push(format!("{:.0}/{} samples per pixel on {device}", img.avg_samples, scene.settings.samples));
        if scene.settings.denoise {
            self.update_status(id, |j| j.status.state = State::Denoising);
            match render::denoise::denoise(&mut img) {
                Ok(dev) => notes.push(format!("denoised on {dev}")),
                Err(e) => notes.push(format!("not denoised: {e}")),
            }
        }
        if cancel.load(Ordering::Relaxed) {
            return self.finish(id, State::Stopped, String::new());
        }
        if let Some(out) = out {
            if matches!(std::fs::symlink_metadata(&out.png), Ok(m) if m.file_type().is_symlink()) {
                return self.finish(id, State::Failed, format!("won't overwrite symlink {}", out.shown_as));
            }
            let bytes = output::encode_png(&img.pixels, img.width, img.height, scene.settings.exposure);
            if let Err(e) = crate::features::workspace::write_atomic(&out.png, &bytes) {
                return self.finish(id, State::Failed, format!("can't write {}: {e}", out.shown_as));
            }
            notes.push(format!("wrote {}", out.shown_as));
        }
        self.update_pixels(id, |j| {
            j.status.width = img.width;
            j.status.height = img.height;
            j.pixels = img.pixels;
            j.status.state = State::Done;
            j.status.seconds = j.started.elapsed().as_secs_f64();
            j.status.message = notes.join(", ");
        });
    }

    /// Exact, row by row. Ok(None) if stopped.
    fn render_cpu(&self, id: u64, scene: &Scene, base: &Path, cancel: &AtomicBool) -> Result<Option<Image>, String> {
        let r = Renderer::new(scene, base)?;
        self.update_status(id, |j| {
            j.status.device = "CPU".into();
            j.status.done = 0;
            j.status.total = scene.settings.height.max(1);
        });
        let w = scene.settings.width as usize;
        let on_row = |y: u32, row: &[DVec3]| {
            self.update_pixels(id, |j| {
                if let Some(dst) = j.pixels.get_mut(y as usize * w..y as usize * w + w) {
                    dst.copy_from_slice(row);
                }
                j.status.done += 1;
            })
        };
        Ok(r.render_live(on_row, cancel))
    }

    /// Cycles, through a USD export: progress only, the image comes at the
    /// end. Ok(None) if stopped.
    fn render_cycles(&self, id: u64, scene: &Scene, base: &Path, cancel: &AtomicBool) -> Result<Option<Image>, String> {
        self.update_status(id, |j| {
            j.status.device = "Cycles".into();
            j.status.done = 0;
            j.status.total = scene.settings.samples.max(1);
        });
        let progress = |done: u32, total: u32| {
            self.update_status(id, |j| {
                j.status.done = done;
                j.status.total = total.max(1);
            })
        };
        crate::features::cycles::render(scene, base, progress, cancel)
    }

    /// Meshed, a pass (one sample per pixel) at a time over the whole
    /// image. Err if there is no usable GPU; Ok((None, dev)) if stopped.
    fn render_gpu(&self, id: u64, scene: &Scene, base: &Path, cancel: &AtomicBool) -> Result<(Option<Image>, String), String> {
        let mut r = GpuRenderer::new(scene, base)?;
        let name = r.device_name().to_string();
        self.update_status(id, |j| {
            j.status.device = name.clone();
            j.status.done = 0;
            j.status.total = scene.settings.samples.max(1);
        });
        let on_update = |done: u32, _total: u32, image: Option<Vec<DVec3>>| {
            if let Some(px) = image {
                self.update_pixels(id, |j| {
                    j.status.done = done;
                    j.pixels = px;
                });
            } else {
                self.update_status(id, |j| {
                    j.status.done = done;
                });
            }
        };
        Ok((r.render_live(on_update, true, cancel)?, name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_render_finishes_and_scopes_png_by_job() {
        let renders = Arc::new(Renders::default());
        let mut scene = rays::lang::compile("settings { width 8  height 8  samples 1  denoise false }\nsphere {}").unwrap();
        scene.settings.denoise = false;
        let id = renders.start(scene, PathBuf::from("."), Some("test.ray".into()), None, Engine::Cpu);
        for _ in 0..200 {
            let s = renders.status();
            if s.state == State::Done {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let s = renders.status();
        assert_eq!(s.job, id);
        assert_eq!(s.state, State::Done, "status={:?}", s.message);
        assert!(renders.png(Some(id)).is_some());
        assert!(renders.png(Some(id + 1)).is_none());
    }
}
