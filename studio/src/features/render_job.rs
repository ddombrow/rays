//! One render at a time, running on its own thread. The browser watches it
//! through `status()` updates and fetches the image as it fills in.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rays::render::{self, Renderer, output};
use rays::scene::Scene;
use serde::Serialize;
use tokio::sync::watch;

use rays::glam::DVec3;

#[derive(Clone, Copy, PartialEq, Serialize)]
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
    /// Rows finished, out of `height`.
    pub rows: u32,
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
    changed: watch::Sender<u64>,
}

/// Where a finished render is written, if anywhere.
pub struct Output {
    pub png: PathBuf,
    pub shown_as: String,
}

impl Default for Renders {
    fn default() -> Self {
        let status = Status { job: 0, state: State::Idle, file: None, width: 0, height: 0, rows: 0, seconds: 0.0, frame: 0, message: String::new() };
        let job = Job { status, pixels: Vec::new(), exposure: 0.0, started: Instant::now(), cancel: Arc::default() };
        Renders { job: Mutex::new(job), changed: watch::channel(0).0 }
    }
}

impl Renders {
    pub fn status(&self) -> Status {
        let mut j = self.job.lock().unwrap();
        if j.status.state == State::Rendering || j.status.state == State::Denoising {
            j.status.seconds = j.started.elapsed().as_secs_f64();
        }
        j.status.clone()
    }

    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.changed.subscribe()
    }

    /// The image so far as a PNG, or None before the first render.
    pub fn png(&self) -> Option<Vec<u8>> {
        let (pixels, w, h, exposure) = {
            let j = self.job.lock().unwrap();
            (j.pixels.clone(), j.status.width, j.status.height, j.exposure)
        };
        (w > 0).then(|| output::encode_png(&pixels, w, h, exposure))
    }

    pub fn stop(&self) {
        self.job.lock().unwrap().cancel.store(true, Ordering::Relaxed);
    }

    /// Stop whatever is running and start rendering `scene`.
    pub fn start(self: &Arc<Self>, scene: Scene, base: PathBuf, file: Option<String>, out: Option<Output>) -> u64 {
        let cancel = Arc::new(AtomicBool::new(false));
        let (w, h) = (scene.settings.width, scene.settings.height);
        let id = {
            let mut j = self.job.lock().unwrap();
            j.cancel.store(true, Ordering::Relaxed);
            let id = j.status.job + 1;
            let frame = j.status.frame + 1;
            j.status = Status { job: id, state: State::Rendering, file, width: w, height: h, rows: 0, seconds: 0.0, frame, message: String::new() };
            // keep the old picture under the new one while it fills in
            if j.pixels.len() != (w * h) as usize {
                j.pixels = vec![DVec3::splat(0.02); (w * h) as usize];
            }
            j.exposure = scene.settings.exposure;
            j.started = Instant::now();
            j.cancel = cancel.clone();
            id
        };
        self.bump();
        let me = self.clone();
        std::thread::spawn(move || me.run(id, scene, base, out, &cancel));
        id
    }

    fn bump(&self) {
        self.changed.send_modify(|v| *v += 1);
    }

    /// Update the job, if it is still the current one.
    fn update(&self, id: u64, f: impl FnOnce(&mut Job)) {
        let mut j = self.job.lock().unwrap();
        if j.status.job == id {
            f(&mut j);
            j.status.frame += 1;
            drop(j);
            self.bump();
        }
    }

    fn finish(&self, id: u64, state: State, message: String) {
        self.update(id, |j| {
            j.status.state = state;
            j.status.seconds = j.started.elapsed().as_secs_f64();
            j.status.message = message;
        });
    }

    fn run(&self, id: u64, scene: Scene, base: PathBuf, out: Option<Output>, cancel: &AtomicBool) {
        let r = match Renderer::new(&scene, &base) {
            Ok(r) => r,
            Err(e) => return self.finish(id, State::Failed, e),
        };
        let w = scene.settings.width as usize;
        let on_row = |y: u32, row: &[DVec3]| {
            self.update(id, |j| {
                j.pixels[y as usize * w..][..w].copy_from_slice(row);
                j.status.rows += 1;
            })
        };
        let Some(mut img) = r.render_live(on_row, cancel) else {
            return self.finish(id, State::Stopped, String::new());
        };
        let mut notes = vec![format!("{:.0}/{} samples per pixel", img.avg_samples, scene.settings.samples)];
        if scene.settings.denoise {
            self.update(id, |j| j.status.state = State::Denoising);
            match render::denoise::denoise(&mut img) {
                Ok(dev) => notes.push(format!("denoised on {dev}")),
                Err(e) => notes.push(format!("not denoised: {e}")),
            }
        }
        if cancel.load(Ordering::Relaxed) {
            return self.finish(id, State::Stopped, String::new());
        }
        if let Some(out) = out {
            match output::save_png(&img, scene.settings.exposure, &out.png) {
                Ok(()) => notes.push(format!("wrote {}", out.shown_as)),
                Err(e) => return self.finish(id, State::Failed, e),
            }
        }
        self.update(id, |j| j.pixels = img.pixels);
        self.finish(id, State::Done, notes.join(", "));
    }
}
