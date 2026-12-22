use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use rays::render::{self, output, Renderer};
use rays::scene::Scene;

const USAGE: &str = "\
rays — a scene description language and path tracer

USAGE:
  rays render <scene.ray|scene.json> [options]   render to PNG
  rays view   <scene.ray> [--screenshot out.png] interactive preview window; reloads on save
  rays check  <scene.ray>                        parse and validate only
  rays compile <scene.ray> [-o scene.json]       print the scene IR as JSON
  rays export <scene.ray> [-o scene.usda]        write USD (.usda text, .usdc/.usd
                                                 binary): meshed, with UsdLux lights;
                                                 or Cycles XML (-o scene.xml)

RENDER OPTIONS:
  -o, --output <file.png>   output path (default: scene name + .png)
  -s, --samples <n>         max samples per pixel (overrides settings)
  -n, --noise <t>           adaptive noise threshold (default 0.004; 0 = off)
  -d, --denoise             run the denoiser (default unless settings say otherwise)
      --no-denoise          skip the denoiser
  -w, --width <n>           image width (height keeps the aspect ratio)
      --height <n>          image height
  -p, --preview             quick look: 1/2 size, 16 samples
  -g, --gpu                 render on the GPU (hardware ray tracing): the
                            scene is meshed, so curves are approximated;
                            every pixel takes all samples (no adaptivity)
  -q, --quiet               no progress output
";

struct Args {
    cmd: String,
    input: PathBuf,
    output: Option<PathBuf>,
    samples: Option<u32>,
    noise: Option<f64>,
    denoise: Option<bool>,
    width: Option<u32>,
    height: Option<u32>,
    preview: bool,
    gpu: bool,
    quiet: bool,
    screenshot: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().ok_or("missing command")?;
    if cmd == "-h" || cmd == "--help" || cmd == "help" {
        return Err(String::new());
    }
    let mut a = Args { cmd, input: PathBuf::new(), output: None, samples: None, noise: None, denoise: None, width: None, height: None, preview: false, gpu: false, quiet: false, screenshot: None };
    let mut input = None;
    while let Some(arg) = it.next() {
        let mut val = |name: &str| it.next().ok_or(format!("{name} needs a value"));
        let num = |s: String, name: &str| s.parse::<u32>().map_err(|_| format!("{name} must be a positive integer, got `{s}`"));
        match arg.as_str() {
            "-o" | "--output" => a.output = Some(PathBuf::from(val(&arg)?)),
            "-s" | "--samples" => a.samples = Some(num(val(&arg)?, &arg)?),
            "-n" | "--noise" => {
                let v = val(&arg)?;
                a.noise = Some(v.parse::<f64>().map_err(|_| format!("--noise must be a number, got `{v}`"))?);
            }
            "-w" | "--width" => a.width = Some(num(val(&arg)?, &arg)?),
            "--height" => a.height = Some(num(val(&arg)?, &arg)?),
            "-p" | "--preview" => a.preview = true,
            "-g" | "--gpu" => a.gpu = true,
            "-d" | "--denoise" => a.denoise = Some(true),
            "--no-denoise" => a.denoise = Some(false),
            "-q" | "--quiet" => a.quiet = true,
            "--screenshot" => a.screenshot = Some(PathBuf::from(val(&arg)?)),
            s if s.starts_with('-') => return Err(format!("unknown option `{s}`")),
            s => {
                if input.replace(PathBuf::from(s)).is_some() {
                    return Err("only one scene file at a time".into());
                }
            }
        }
    }
    a.input = input.ok_or("missing scene file")?;
    Ok(a)
}

fn load(path: &Path) -> Result<Scene, String> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("can't read {}: {e}", path.display()))?;
    if path.extension().is_some_and(|e| e == "json") {
        return serde_json::from_str(&src).map_err(|e| format!("{}: invalid scene JSON: {e}", path.display()));
    }
    rays::lang::compile_in(&src, path.parent().unwrap_or(Path::new("."))).map_err(|e| e.render(&path.display().to_string(), &src))
}

fn run(a: Args) -> Result<(), String> {
    if a.cmd == "view" {
        // the viewer loads (and reloads) the scene itself
        return rays::view::run(a.input, a.screenshot);
    }
    let mut scene = load(&a.input)?;
    for w in render::warnings(&scene) {
        eprintln!("warning: {w}");
    }
    match a.cmd.as_str() {
        "check" => {
            println!(
                "ok: {} objects, {} lights, {} materials, {}x{} @ {} spp",
                scene.objects.len(),
                scene.lights.len(),
                scene.materials.len(),
                scene.settings.width,
                scene.settings.height,
                scene.settings.samples
            );
            Ok(())
        }
        "compile" => {
            let json = serde_json::to_string_pretty(&scene).map_err(|e| e.to_string())?;
            match a.output {
                Some(p) => std::fs::write(&p, json).map_err(|e| format!("can't write {}: {e}", p.display())),
                None => {
                    println!("{json}");
                    Ok(())
                }
            }
        }
        "export" => {
            let out = a.output.clone().unwrap_or_else(|| a.input.with_extension("usda"));
            let base = a.input.parent().unwrap_or(Path::new("."));
            let t = Instant::now();
            let scene = rays::displace::bake(scene)?;
            let notes = if out.extension().is_some_and(|e| e == "xml") {
                rays::cycles_xml::export(&scene, base, &out)?
            } else {
                rays::usd::export(&scene, base, &out)?
            };
            if !a.quiet {
                println!("wrote {} ({:.1}s)", out.display(), t.elapsed().as_secs_f64());
                for n in notes {
                    println!("note: {n}");
                }
            }
            Ok(())
        }
        "render" => {
            let st = &mut scene.settings;
            let aspect = st.height as f64 / st.width as f64;
            if a.preview {
                st.width = (st.width / 2).max(1);
                st.height = (st.height / 2).max(1);
                st.samples = st.samples.min(16);
            }
            match (a.width, a.height) {
                (Some(0), _) | (_, Some(0)) => return Err("width and height must be positive integers".into()),
                (Some(w), Some(h)) => (st.width, st.height) = (w, h),
                (Some(w), None) => (st.width, st.height) = (w, ((w as f64 * aspect).round() as u32).max(1)),
                (None, Some(h)) => (st.width, st.height) = (((h as f64 / aspect).round() as u32).max(1), h),
                _ => {}
            }
            if st.width == 0 || st.height == 0 {
                return Err("width and height must be positive integers".into());
            }
            if let Some(s) = a.samples {
                if s == 0 {
                    return Err("samples must be a positive integer".into());
                }
                st.samples = s;
            }
            if let Some(n) = a.noise {
                st.noise_threshold = n.max(0.0);
            }
            if let Some(d) = a.denoise {
                st.denoise = d;
            }
            let out = a.output.unwrap_or_else(|| a.input.with_extension("png"));
            let base = a.input.parent().unwrap_or(Path::new("."));
            let t = Instant::now();
            // displacement is diced for the size actually rendered
            let scene = rays::displace::bake(scene)?;
            if !a.quiet && t.elapsed().as_secs_f64() > 0.5 {
                eprintln!("displaced in {:.1}s", t.elapsed().as_secs_f64());
            }
            let quiet = a.quiet;
            let progress = |done: usize, total: usize| {
                if !quiet && (done % 16 == 0 || done == total) {
                    eprint!("\rrendering {:3}%", done * 100 / total);
                }
            };
            let (mut img, mut note) = if a.gpu {
                let mut r = rays::gpu::GpuRenderer::new(&scene, base)?;
                if !quiet {
                    eprintln!("GPU: {}, {} triangles (meshed in {:.1}s)", r.device_name(), r.triangles, t.elapsed().as_secs_f64());
                }
                let img = r.render(progress)?;
                (img, format!(", on {}", r.device_name()))
            } else {
                (Renderer::new(&scene, base)?.render(progress), String::new())
            };
            if !quiet {
                eprintln!();
            }
            if scene.settings.denoise {
                match render::denoise::denoise(&mut img) {
                    Ok(dev) => note += &format!(", denoised on {dev}"),
                    Err(e) => eprintln!("warning: {e}; saving the noisy image"),
                }
            }
            output::save_png(&img, scene.settings.exposure, &out)?;
            println!(
                "wrote {} ({}x{}, {:.0}/{} spp avg{note}, {:.1}s)",
                out.display(),
                img.width,
                img.height,
                img.avg_samples,
                scene.settings.samples,
                t.elapsed().as_secs_f64()
            );
            Ok(())
        }
        other => Err(format!("unknown command `{other}`")),
    }
}

fn main() -> ExitCode {
    match parse_args().and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.is_empty() => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprint!("{e}");
            if !e.ends_with('\n') {
                eprintln!();
            }
            if !e.contains("error:") && !e.starts_with("can't") {
                eprint!("\n{USAGE}");
            }
            ExitCode::FAILURE
        }
    }
}
