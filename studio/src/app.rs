use std::path::Path;
use std::sync::Arc;

use futures_util::{Stream, stream};
use serde::{Deserialize, Serialize};
use topcoat::{
    Result,
    asset::{AssetBundle, RouterBuilderAssetExt, asset},
    context::{Cx, context},
    font::{Font, fontsource::fontsource_font},
    icon::{icon, iconify::iconify_icon},
    router::{
        HeaderMap, HeaderValue, RouterBuilderDiscoverExt, Router, Slot, StatusCode,
        content::{Json, sse::{Event, KeepAlive, Sse}},
        header, layout, module_router, page, query_params, route,
    },
    runtime::RuntimeLayer,
    tailwind,
    view::{View, attributes, view},
};

use crate::components::{
    badge::{BadgeVariant, badge},
    button::{ButtonSize, ButtonVariant, button},
    kbd::kbd,
    progress::progress,
    spinner::spinner,
};
use crate::features::render_job::{Engine, Output, Renders};
use crate::features::workspace::Workspace;

/// The Geist font family, loaded from Fontsource.
const GEIST: Font = fontsource_font!(GEIST, weight: [400, 700], style: Normal);

/// Shared by every request.
struct Studio {
    ws: Arc<Workspace>,
    renders: Arc<Renders>,
}

/// Cap Studio renders at 16 megapixels (4096×4096) to prevent OOM from tiny inputs.
const MAX_RENDER_PIXELS: u64 = 4096 * 4096;

pub fn router(ws: Workspace) -> Router {
    module_router!()
        .discover()
        .assets(AssetBundle::load().unwrap())
        .with(Studio { ws: Arc::new(ws), renders: Arc::default() })
        // Lets the browser runtime rerun pages; register it after other layers.
        .layer(RuntimeLayer::new())
        .build()
}

const NEW_SCENE: &str = "settings { width 640  height 360  samples 64 }
camera   { position <0, 1.5, 5>  look_at <0, 0.5, 0>  fov 40 }
sun      { elevation 40  azimuth -30 }

plane  { material { color checker(#ddd, #888, 0.5) } }
sphere { center <0, 0.6, 0>  radius 0.6  material gold }
";

#[layout]
async fn root(cx: &Cx, slot: Slot<'_>) -> Result<impl View> {
    Ok(view! {
        <!DOCTYPE html>
        <html lang="en" class="dark" style="color-scheme: dark">
            <head>
                <meta charset="utf-8">
                <meta name="viewport" content="width=device-width, initial-scale=1">
                <title>"rays studio"</title>
                <link rel="stylesheet" href=(tailwind::stylesheet!())>
                topcoat::font::link(font: GEIST)
                topcoat::runtime::script()
                topcoat::dev::script()
            </head>
            <body class="h-dvh overflow-hidden">(slot)</body>
        </html>
    })
}

#[query_params(error = bad_request)]
struct EditQuery {
    file: Option<String>,
}

#[query_params(error = bad_request)]
struct ImageQuery {
    job: Option<u64>,
}

#[page]
async fn home(cx: &Cx) -> Result<impl View> {
    let studio = context::<Studio>(cx);
    let ws = studio.ws.clone();
    let scenes = tokio::task::spawn_blocking(move || ws.scenes()).await.unwrap_or_default();
    let query = query_params::<EditQuery>(cx)?;
    let requested = query.file.clone().or_else(|| scenes.first().cloned()).unwrap_or_else(|| "scene.ray".into());
    let ws = studio.ws.clone();
    let req = requested.clone();
    let loaded = tokio::task::spawn_blocking(move || ws.read_scene(&req)).await.unwrap_or_else(|_| Err("read cancelled".into()));
    let (file, source, exists, load_error) = match loaded {
        Ok(Some(s)) => (requested, s, true, None),
        Ok(None) => (requested, NEW_SCENE.to_string(), false, None),
        Err(e) => {
            // Do not silently substitute NEW_SCENE over an unreadable or invalid file
            // (or point at scene.ray, which might already exist): leave the buffer
            // unnamed until the user picks a file name on Save.
            (String::new(), NEW_SCENE.to_string(), false, Some(e))
        }
    };
    let cycles = crate::features::cycles::binary().is_some();
    // Names the editor colors, straight from the language.
    let names = serde_json::json!({
        "blocks": rays::lang::eval::BLOCK_KINDS,
        "functions": rays::lang::eval::BUILTIN_FUNCS,
    })
    .to_string();

    Ok(view! {
        <div id="studio" class="flex h-full flex-col bg-background text-foreground" data-file=(&file) data-exists=(if exists { "1" } else { "0" }) data-load-error=(load_error.as_deref().unwrap_or(""))>
            <header class="flex h-12 shrink-0 items-center gap-2 border-b border-border px-3">
                <span class="font-bold tracking-tight">"rays"</span>
                <span class="text-muted-foreground">"studio"</span>
                <span class="mx-2 h-5 w-px bg-border"></span>
                <span id="file-name" class="font-mono text-sm">(if file.is_empty() { "(unsaved)" } else { &file })</span>
                badge(variant: BadgeVariant::Secondary, attrs: attributes! { id="dirty" hidden=(true) }, "unsaved")
                <span class="flex-1"></span>
                button(variant: ButtonVariant::Ghost, size: ButtonSize::Sm, attrs: attributes! { id="save" title="Save (Ctrl+S)" },
                    icon(data: iconify_icon!("lucide:save")) "Save" kbd("Ctrl S"))
                <select id="engine" class="h-8 rounded-md border border-border bg-background px-2 text-sm text-muted-foreground" title="CPU: the exact renderer. GPU: hardware ray tracing, much faster; curved shapes become fine meshes. Cycles: Blender's renderer, through a USD export, for reference.">
                    <option value="cpu">"CPU"</option>
                    <option value="gpu" selected=(true)>"GPU"</option>
                    if cycles {
                        <option value="cycles">"Cycles"</option>
                    } else {
                        <option value="cycles" disabled=(true)>"Cycles (set RAYS_CYCLES)"</option>
                    }
                </select>
                button(variant: ButtonVariant::Secondary, size: ButtonSize::Sm, attrs: attributes! { id="preview" title="Quick render: half size, 16 samples (Ctrl+Shift+Enter)" },
                    icon(data: iconify_icon!("lucide:eye")) "Preview")
                button(size: ButtonSize::Sm, attrs: attributes! { id="render" title="Render at full quality and save the PNG (Ctrl+Enter)" },
                    icon(data: iconify_icon!("lucide:play")) "Render" kbd(attrs: attributes! { class="bg-primary-foreground/15 text-primary-foreground" }, "Ctrl ⏎"))
                button(variant: ButtonVariant::Destructive, size: ButtonSize::Sm, attrs: attributes! { id="stop" title="Stop rendering (Esc)" hidden=(true) },
                    icon(data: iconify_icon!("lucide:square")) "Stop")
            </header>

            <div id="panes" class="flex min-h-0 flex-1">
                <nav class="w-56 shrink-0 overflow-y-auto border-r border-border p-2 text-sm">
                    <div class="flex items-center justify-between px-2 pb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
                        "Scenes"
                        <button id="new-file" class="rounded p-1 hover:bg-foreground/10" title="New scene">icon(data: iconify_icon!("lucide:file-plus"), label: "New scene")</button>
                    </div>
                    for scene in &scenes {
                        <a
                            href=(format!("/?file={scene}"))
                            class=(if *scene == file { "file active" } else { "file" })
                        >
                            icon(data: iconify_icon!("lucide:file-code"))
                            <span class="truncate">(scene)</span>
                        </a>
                    }
                    if !exists && !file.is_empty() {
                        <a href="#" class="file active">icon(data: iconify_icon!("lucide:file-code")) <span class="truncate">(&file) " (new)"</span></a>
                    }
                </nav>

                <section class="flex min-w-0 flex-1 flex-col">
                    <div id="editor" class="editor">
                        <div class="gutter" aria-hidden="true"></div>
                        <div class="code">
                            <pre class="highlight" aria-hidden="true"></pre>
                            <textarea id="source" spellcheck="false" autocapitalize="off" autocomplete="off" aria-label="Scene source">(source)</textarea>
                        </div>
                    </div>
                    <div id="check" class="h-8 shrink-0 truncate border-t border-border px-3 font-mono text-xs leading-8 text-muted-foreground"></div>
                </section>

                <div id="splitter" class="w-1 shrink-0 cursor-col-resize bg-border hover:bg-primary/60"></div>

                <section id="render-pane" class="flex w-[45%] min-w-64 flex-col">
                    <div class="viewport">
                        <img id="image" alt="Rendered image" hidden=(true)>
                        <p id="placeholder" class="text-sm text-muted-foreground">"Press Render to see the scene."</p>
                    </div>
                    <div class="flex h-8 shrink-0 items-center gap-3 border-t border-border px-3 text-xs text-muted-foreground">
                        <span id="busy" hidden=(true)>spinner()</span>
                        <div class="w-28 shrink-0">progress(value: 0.0, attrs: attributes! { id="progress" aria-label="Render progress" })</div>
                        <span id="render-status" class="min-w-0 flex-1 truncate font-mono"></span>
                        <a id="download" class="shrink-0 whitespace-nowrap hover:text-foreground" hidden=(true)>"Download PNG"</a>
                    </div>
                </section>
            </div>

            <section class="flex h-40 shrink-0 flex-col border-t border-border">
                <div class="flex items-center justify-between px-3 py-1 text-xs font-medium uppercase tracking-wide text-muted-foreground">
                    "Messages"
                    <button id="clear" class="normal-case hover:text-foreground">"Clear"</button>
                </div>
                <div id="messages" class="flex-1 overflow-y-auto px-3 pb-2 font-mono text-xs"></div>
            </section>

            <script type="application/json" id="names">(names)</script>
            <script type="module" src=(asset!("./editor.js"))></script>
        </div>
    })
}

// ---- JSON API used by editor.js ------------------------------------------

#[derive(Serialize)]
struct SourceError {
    line: usize,
    col: usize,
    message: String,
    hint: Option<String>,
    /// The full error with a source snippet, as the CLI prints it.
    text: String,
}

#[derive(Serialize, Default)]
struct CheckResult {
    ok: bool,
    summary: String,
    warnings: Vec<String>,
    error: Option<SourceError>,
}

#[derive(Deserialize)]
struct CheckInput {
    file: Option<String>,
    source: String,
}

/// Compile `source`, reading relative paths (height field images) from the
/// scene's folder in the workspace, sandboxed to `ws.root()`.
fn compile(ws: &Workspace, file: Option<&str>, source: &str) -> std::result::Result<rays::scene::Scene, SourceError> {
    let path = file.and_then(|f| ws.resolve(f).ok());
    let dir = path.as_deref().and_then(Path::parent).unwrap_or(ws.root());
    let scene = rays::lang::compile_in_sandbox(source, dir, ws.root()).map_err(|e| SourceError {
        line: e.span.line,
        col: e.span.col,
        message: e.msg.clone(),
        hint: e.hint.clone(),
        text: e.render(file.unwrap_or("scene.ray"), source),
    })?;
    if let rays::scene::Sky::Hdri { path: hdri, .. } = &scene.sky {
        ws.resolve_asset(dir, hdri).map_err(|msg| SourceError {
            line: 1,
            col: 1,
            message: msg.clone(),
            hint: Some("HDRI files must live inside the workspace".into()),
            text: msg,
        })?;
    }
    Ok(scene)
}

#[route(POST "/api/check")]
async fn check(cx: &Cx, Json(input): Json<CheckInput>) -> Result<Json<CheckResult>> {
    let ws = context::<Studio>(cx).ws.clone();
    let res = tokio::task::spawn_blocking(move || compile(&ws, input.file.as_deref(), &input.source))
        .await
        .unwrap_or_else(|_| Err(SourceError { line: 1, col: 1, message: "check interrupted".into(), hint: None, text: "check interrupted".into() }));
    Ok(Json(match res {
        Ok(s) => CheckResult {
            ok: true,
            summary: format!(
                "{} objects, {} lights · {}×{} @ {} spp",
                s.objects.len(),
                s.lights.len(),
                s.settings.width,
                s.settings.height,
                s.settings.samples
            ),
            warnings: rays::render::warnings(&s),
            error: None,
        },
        Err(e) => CheckResult { error: Some(e), ..Default::default() },
    }))
}

#[derive(Serialize)]
struct Saved {
    ok: bool,
    message: String,
}

#[derive(Deserialize)]
struct SaveInput {
    file: String,
    source: String,
}

#[route(POST "/api/save")]
async fn save(cx: &Cx, Json(input): Json<SaveInput>) -> Result<Json<Saved>> {
    let ws = context::<Studio>(cx).ws.clone();
    let file = input.file.clone();
    let res = tokio::task::spawn_blocking(move || ws.write(&input.file, &input.source))
        .await
        .unwrap_or_else(|_| Err("save interrupted".into()));
    Ok(Json(match res {
        Ok(()) => Saved { ok: true, message: format!("saved {file}") },
        Err(message) => Saved { ok: false, message },
    }))
}

#[derive(Deserialize)]
struct RenderInput {
    file: Option<String>,
    source: String,
    preview: bool,
    /// CPU, GPU (falls back to the CPU without one) or Cycles.
    #[serde(default)]
    engine: Option<Engine>,
    /// Older clients: render on the GPU.
    #[serde(default)]
    gpu: bool,
}

#[route(POST "/api/render")]
async fn render(cx: &Cx, Json(input): Json<RenderInput>) -> Result<Json<CheckResult>> {
    let studio = context::<Studio>(cx);
    let ws = studio.ws.clone();
    let file_for_compile = input.file.clone();
    let src_for_compile = input.source.clone();
    let mut scene = match tokio::task::spawn_blocking(move || compile(&ws, file_for_compile.as_deref(), &src_for_compile))
        .await
        .unwrap_or_else(|_| Err(SourceError { line: 1, col: 1, message: "compile interrupted".into(), hint: None, text: "compile interrupted".into() }))
    {
        Ok(s) => s,
        Err(e) => return Ok(Json(CheckResult { error: Some(e), ..Default::default() })),
    };
    let path = match input.file.as_deref() {
        Some(f) => match studio.ws.resolve(f) {
            Ok(p) => Some(p),
            Err(msg) => {
                return Ok(Json(CheckResult {
                    error: Some(SourceError { line: 1, col: 1, message: msg.clone(), hint: None, text: msg }),
                    ..Default::default()
                }));
            }
        },
        None => None,
    };
    let base = path.as_deref().and_then(Path::parent).unwrap_or(studio.ws.root()).to_path_buf();
    let st = &mut scene.settings;
    let summary = if input.preview {
        st.width = (st.width / 2).max(1);
        st.height = (st.height / 2).max(1);
        st.samples = st.samples.min(16);
        format!("preview {}×{} @ {} spp", st.width, st.height, st.samples)
    } else {
        format!("render {}×{} @ {} spp", st.width, st.height, st.samples)
    };
    if (st.width as u64).saturating_mul(st.height as u64) > MAX_RENDER_PIXELS {
        let msg = format!("render size {}×{} exceeds Studio's limit ({} megapixels)", st.width, st.height, MAX_RENDER_PIXELS / 1_000_000);
        return Ok(Json(CheckResult {
            error: Some(SourceError { line: 1, col: 1, message: msg.clone(), hint: Some("use the `rays render` CLI for huge images".into()), text: msg }),
            ..Default::default()
        }));
    }
    // Full renders are saved next to the scene, as `rays render` does.
    let out = match (&input.file, input.preview) {
        (Some(f), false) => match studio.ws.resolve_output_png(f) {
            Ok(png) => Some(Output { png, shown_as: Path::new(f).with_extension("png").display().to_string() }),
            Err(msg) => {
                return Ok(Json(CheckResult {
                    error: Some(SourceError { line: 1, col: 1, message: msg.clone(), hint: None, text: msg }),
                    ..Default::default()
                }));
            }
        },
        _ => None,
    };
    let warnings = rays::render::warnings(&scene);
    let engine = input.engine.unwrap_or(if input.gpu { Engine::Gpu } else { Engine::Cpu });
    studio.renders.start(scene, base, input.file, out, engine);
    Ok(Json(CheckResult { ok: true, summary, warnings, error: None }))
}

#[route(POST "/api/stop")]
async fn stop(cx: &Cx) -> Result<Json<bool>> {
    context::<Studio>(cx).renders.stop();
    Ok(Json(true))
}

/// The image so far.
#[route(GET "/api/image.png")]
async fn image(cx: &Cx) -> Result<(StatusCode, HeaderMap, Vec<u8>)> {
    let renders = context::<Studio>(cx).renders.clone();
    let job = query_params::<ImageQuery>(cx)?.job;
    let mut headers = HeaderMap::new();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    let png = match tokio::task::spawn_blocking(move || renders.png(job)).await {
        Ok(png) => png,
        Err(_) => return Ok((StatusCode::INTERNAL_SERVER_ERROR, headers, b"image encoding failed".to_vec())),
    };
    Ok(match png {
        Some(png) => {
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
            (StatusCode::OK, headers, png)
        }
        None => (StatusCode::NOT_FOUND, headers, b"nothing rendered yet".to_vec()),
    })
}

/// The last full render saved next to a scene (`scene.png`), if any: what
/// the render pane shows when a file is opened.
#[route(GET "/api/saved.png")]
async fn saved(cx: &Cx) -> Result<(StatusCode, HeaderMap, Vec<u8>)> {
    let ws = context::<Studio>(cx).ws.clone();
    let file = query_params::<EditQuery>(cx)?.file.clone();
    let mut headers = HeaderMap::new();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    let png = match file {
        Some(f) => tokio::task::spawn_blocking(move || ws.read_saved_png(&f)).await.ok().flatten(),
        None => None,
    };
    Ok(match png {
        Some(png) => {
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
            (StatusCode::OK, headers, png)
        }
        None => (StatusCode::NOT_FOUND, headers, b"no saved render".to_vec()),
    })
}

/// Render status as server-sent events: one now, then one per change, at
/// most ten a second.
#[route(GET "/api/events")]
async fn events(cx: &Cx) -> Result<Sse<impl Stream<Item = Result<Event>> + use<>>> {
    let renders = context::<Studio>(cx).renders.clone();
    let rx = renders.subscribe();
    let events = stream::unfold((renders, rx, true), |(renders, mut rx, first)| async move {
        if !first {
            rx.changed().await.ok()?;
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            rx.mark_unchanged();
        }
        let event = Event::new().event("status").json_data(&renders.status());
        Some((event, (renders, rx, false)))
    });
    Ok(Sse::new(events).keep_alive(KeepAlive::new()))
}
