//! rays studio: a browser UI for writing and rendering .ray scenes, in the
//! spirit of the old POV-Ray editor. Serves the scenes in one directory.
//!
//! Usage: `rays-studio [dir]`. Listens on 127.0.0.1:3000; set HOST and PORT
//! to change that.

mod app;
mod components;
mod features;

use std::path::PathBuf;

#[tokio::main]
async fn main() {
    let dir = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    let ws = match features::workspace::Workspace::new(&dir) {
        Ok(ws) => ws,
        Err(e) => {
            eprintln!("can't open {}: {e}", dir.display());
            std::process::exit(1);
        }
    };
    let host = std::env::var("HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let port = std::env::var("PORT").unwrap_or_else(|_| "3000".into());
    eprintln!("rays studio: {} scenes in {}", ws.scenes().len(), ws.root().display());
    eprintln!("open http://{host}:{port}");
    if !matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1") {
        eprintln!("note: anyone who can reach {host} can read and change the .ray files here");
    }
    topcoat::start(app::router(ws)).await.unwrap();
}
