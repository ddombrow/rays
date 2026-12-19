# rays studio

A browser editor for `.ray` scenes, in the spirit of the old POV-Ray editor:
scene list, highlighted editor with live error checking, a render window
that fills in as it renders, and a message log.

```sh
cargo install topcoat-cli   # once; needs Rust 1.99+
just serve                  # from the repository root; serves the scenes under .
```

Then open <http://127.0.0.1:3000>. To use it from another machine:

- **Tailscale:** `just tailnet` serves it at `https://<this-host>.<tailnet>.ts.net:10000`
  through `tailscale serve` (HTTPS, tailnet only; the server itself stays on
  localhost). Ctrl+C stops both. Pick the port with `just tailnet . 443` if 443 is
  free; `tailscale serve` only allows 443, 8443 and 10000.
- **SSH:** `ssh -L 3000:127.0.0.1:3000 this-host`, then open the local URL.

Anyone who can reach it can read and change `.ray` files in the served
directory, so never expose it publicly (`tailscale funnel`).

| Key | |
| --- | --- |
| Ctrl+Enter | render (full quality; writes `scene.png` next to the scene) |
| Ctrl+Shift+Enter | preview (half size, 16 samples; nothing written) |
| Esc | stop rendering |
| Ctrl+S | save |

The engine menu in the toolbar (remembered by the browser) picks the
renderer:

- **GPU** (default): hardware ray tracing (`rays render --gpu`). The whole
  image sharpens pass by pass, many times faster. Curved shapes are traced
  as fine meshes. Without a usable GPU, renders fall back to the CPU and the
  log says why.
- **CPU**: the exact renderer; fills in row by row.
- **Cycles**: Blender's renderer, for reference. The scene goes out as USD
  (`rays export`) and Cycles' standalone `cycles` binary renders it on the
  CPU; the image appears when it is done (progress shows samples), and is
  denoised without guides. Set `RAYS_CYCLES` to the `cycles` binary, or put
  it on the PATH; otherwise the option is greyed out. Cycles must be built
  with USD support. Its stock USD reader drops instancing (instanced meshes
  collapse onto one); `scripts/cycles-usd-instancing.patch` fixes that.

The render pane belongs to the open file: switching files shows that
file's last saved render (`scene.png`), if there is one. A render of another
file carries on in the background; the status line says which, and Stop
stops it.

Click the image to toggle 1:1 pixels. Drag the bar left of the render pane to resize it.

Built with [Topcoat](https://github.com/tokio-rs/topcoat). `src/app.rs` has the page
and the JSON/SSE routes, `src/features/` the render job and the workspace's file
access, `src/editor.js` the client side, and `src/components/` the Topcoat UI
components (vendored; edit freely, `components.toml` tracks them).
