//! The directory of scenes the studio edits. Every path from the browser is
//! checked to stay inside it.

use std::path::{Component, Path, PathBuf};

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
    /// could leave the workspace or isn't a `.ray` file.
    pub fn resolve(&self, rel: &str) -> Result<PathBuf, String> {
        let p = Path::new(rel);
        let plain = p.components().all(|c| matches!(c, Component::Normal(_)));
        if rel.is_empty() || !plain {
            return Err(format!("`{rel}` is not a path inside the workspace"));
        }
        if p.extension().is_none_or(|e| e != "ray") {
            return Err(format!("`{rel}` is not a .ray file"));
        }
        let full = self.root.join(p);
        // Symlinks could still point outside: check where the folder really is.
        let dir = full.parent().unwrap_or(&self.root);
        match dir.canonicalize() {
            Ok(d) if d.starts_with(&self.root) => Ok(full),
            Ok(_) => Err(format!("`{rel}` is outside the workspace")),
            Err(_) => Err(format!("folder for `{rel}` doesn't exist")),
        }
    }

    pub fn read(&self, rel: &str) -> Result<String, String> {
        let p = self.resolve(rel)?;
        std::fs::read_to_string(&p).map_err(|e| format!("can't read {rel}: {e}"))
    }

    pub fn write(&self, rel: &str, text: &str) -> Result<(), String> {
        let p = self.resolve(rel)?;
        if p.is_symlink() {
            return Err(format!("won't write through the symlink {rel}"));
        }
        std::fs::write(&p, text).map_err(|e| format!("can't write {rel}: {e}"))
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
        for bad in ["../x.ray", "/etc/x.ray", "examples/../../x.ray", "Cargo.toml", "", "missing/dir/x.ray"] {
            assert!(ws.resolve(bad).is_err(), "{bad} should be refused");
        }
        assert!(ws.scenes().contains(&"examples/blob.ray".to_string()));
    }
}
