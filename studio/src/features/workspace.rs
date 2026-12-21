//! The directory of scenes the studio edits. Every path from the browser is
//! checked to stay inside it.

use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Write `data` to a unique sibling dotfile and rename it onto `path` atomically.
/// Never collides on concurrent writes and cleans up the temp file on failure.
pub fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let pid = std::process::id();
    let mut tmp = None;
    let mut file = None;
    for _ in 0..32 {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".{name}.{pid}.{seq}.tmp"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(f) => {
                tmp = Some(candidate);
                file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    let (tmp, mut file) = match (tmp, file) {
        (Some(t), Some(f)) => (t, f),
        _ => return Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "can't allocate temp file")),
    };
    let res = file.write_all(data).and_then(|()| file.flush()).and_then(|()| {
        drop(file);
        std::fs::rename(&tmp, path)
    });
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

pub struct Workspace {
    root: PathBuf,
}

/// Directories that never hold scenes worth listing (`src` holds the
/// language prelude, which isn't a scene).
const SKIP: &[&str] = &["target", "third_party", "node_modules", "src"];

impl Workspace {
    pub fn new(root: &Path) -> std::io::Result<Workspace> {
        Ok(Workspace { root: root.canonicalize()? })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Every `.ray` file, as sorted paths relative to the root.
    pub fn scenes(&self) -> Vec<String> {
        let mut out = Vec::new();
        walk(&self.root, &self.root, 0, &mut out);
        out.sort_by(|a, b| (a.matches('/').count(), a).cmp(&(b.matches('/').count(), b)));
        out
    }

    /// Resolve a relative scene path from the browser, refusing anything that
    /// could leave the workspace, enter hidden/skipped folders, or isn't a `.ray` file.
    pub fn resolve(&self, rel: &str) -> Result<PathBuf, String> {
        let p = Path::new(rel);
        let plain = p.components().all(|c| match c {
            Component::Normal(s) => {
                let s = s.to_string_lossy();
                !s.starts_with('.') && !SKIP.contains(&s.as_ref())
            }
            _ => false,
        });
        if rel.is_empty() || !plain {
            return Err(format!("`{rel}` is not a path inside the workspace"));
        }
        if p.extension().is_none_or(|e| e != "ray") {
            return Err(format!("`{rel}` is not a .ray file"));
        }
        let full = self.root.join(p);
        // Symlinks could still point outside: check where the folder really is.
        let dir = full.parent().unwrap_or(&self.root);
        let file_name = full.file_name().ok_or_else(|| format!("`{rel}` is not a valid file name"))?;
        match dir.canonicalize() {
            Ok(d) if d.starts_with(&self.root) => Ok(d.join(file_name)),
            Ok(_) => Err(format!("`{rel}` is outside the workspace")),
            Err(_) => Err(format!("folder for `{rel}` doesn't exist")),
        }
    }

    /// Resolve a relative asset path (e.g., HDRI sky) from `base` and verify it
    /// points to a regular file strictly inside the workspace.
    pub fn resolve_asset(&self, base: &Path, asset: &str) -> Result<PathBuf, String> {
        let p = Path::new(asset);
        if asset.is_empty()
            || p.is_absolute()
            || !p.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return Err(format!("asset path `{asset}` must stay inside the workspace"));
        }
        let full = base.join(p);
        let canon = full.canonicalize().map_err(|_| format!("can't find asset `{asset}` inside the workspace"))?;
        if !canon.starts_with(&self.root) || !canon.is_file() {
            return Err(format!("asset path `{asset}` is outside the workspace"));
        }
        Ok(canon)
    }

    /// Read a scene file: `Ok(Some(text))` if it exists, `Ok(None)` if it does
    /// not yet exist, `Err` for invalid paths, symlinks, or I/O/UTF-8 errors.
    pub fn read_scene(&self, rel: &str) -> Result<Option<String>, String> {
        let p = self.resolve(rel)?;
        match std::fs::symlink_metadata(&p) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!("won't read through the symlink {rel}"));
                }
                if !meta.is_file() {
                    return Err(format!("`{rel}` is not a regular file"));
                }
                std::fs::read_to_string(&p).map(Some).map_err(|e| format!("can't read {rel}: {e}"))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("can't read {rel}: {e}")),
        }
    }

    /// Read the saved `.png` next to a scene, refusing symlinks.
    pub fn read_saved_png(&self, rel: &str) -> Option<Vec<u8>> {
        let p = self.resolve(rel).ok()?.with_extension("png");
        let meta = std::fs::symlink_metadata(&p).ok()?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return None;
        }
        std::fs::read(&p).ok()
    }

    /// Resolve the `.png` output path next to a scene, refusing symlinks.
    pub fn resolve_output_png(&self, rel: &str) -> Result<PathBuf, String> {
        let p = self.resolve(rel)?.with_extension("png");
        if matches!(std::fs::symlink_metadata(&p), Ok(m) if m.file_type().is_symlink()) {
            return Err(format!("won't write PNG through the symlink {}", p.display()));
        }
        Ok(p)
    }

    pub fn write(&self, rel: &str, text: &str) -> Result<(), String> {
        let p = self.resolve(rel)?;
        if matches!(std::fs::symlink_metadata(&p), Ok(m) if m.file_type().is_symlink()) {
            return Err(format!("won't write through the symlink {rel}"));
        }
        write_atomic(&p, text.as_bytes()).map_err(|e| format!("can't save {rel}: {e}"))
    }
}

fn walk(root: &Path, dir: &Path, depth: usize, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Ok(ty) = e.file_type() else { continue };
        if ty.is_dir() && depth < 4 && !name.starts_with('.') && !SKIP.contains(&name.as_str()) {
            walk(root, &e.path(), depth + 1, out);
        } else if ty.is_file()
            && name.ends_with(".ray")
            && let Ok(rel) = e.path().strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_stay_inside() {
        let ws = Workspace::new(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()).unwrap();
        assert!(ws.resolve("examples/blob.ray").is_ok());
        assert!(ws.resolve("new.ray").is_ok());
        for bad in ["../x.ray", "/etc/x.ray", "examples/../../x.ray", "Cargo.toml", "", "missing/dir/x.ray", "src/lang/prelude.ray", ".git/x.ray"] {
            assert!(ws.resolve(bad).is_err(), "{bad} should be refused");
        }
        assert!(ws.scenes().contains(&"examples/blob.ray".to_string()));
    }

    #[test]
    fn assets_and_symlinks_stay_inside() {
        let base = std::env::temp_dir().join(format!("rays-ws-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let outside = base.join("outside");
        let root = base.join("ws");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(outside.join("secret.ray"), "secret").unwrap();
        std::fs::write(outside.join("secret.hdr"), "hdr").unwrap();
        std::fs::write(root.join("ok.hdr"), "hdr").unwrap();

        let ws = Workspace::new(&root).unwrap();
        assert!(ws.read_scene("new.ray").unwrap().is_none());
        assert!(ws.resolve_asset(ws.root(), "ok.hdr").is_ok());
        assert!(ws.resolve_asset(ws.root(), "../outside/secret.hdr").is_err());
        assert!(ws.resolve_asset(ws.root(), "/etc/passwd").is_err());

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside.join("secret.ray"), root.join("link.ray")).unwrap();
            std::os::unix::fs::symlink(outside.join("secret.hdr"), root.join("link.hdr")).unwrap();
            std::os::unix::fs::symlink(outside.join("secret.hdr"), root.join("link.png")).unwrap();
            assert!(ws.read_scene("link.ray").is_err());
            assert!(ws.write("link.ray", "x").is_err());
            assert!(ws.resolve_asset(ws.root(), "link.hdr").is_err());
            assert!(ws.read_saved_png("link.ray").is_none());
            assert!(ws.resolve_output_png("link.ray").is_err());
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}
