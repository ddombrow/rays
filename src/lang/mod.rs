//! The .ray scene language: lexer → parser → evaluator → lowering to IR.

pub mod ast;
pub mod error;
pub mod eval;
pub mod lexer;
pub mod lower;
pub mod parser;
pub mod trace;

#[cfg(test)]
mod tests;

use crate::scene::Scene;
pub use error::Error;

/// Compile scene source text into the scene IR.
///
/// Runs on its own thread with a generous stack, so that deeply recursive
/// scene functions reach the evaluator's depth limit (a proper error)
/// rather than overflowing the stack.
pub fn compile(src: &str) -> Result<Scene, Error> {
    std::thread::scope(|s| {
        let worker = std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(s, || compile_here(src));
        match worker.expect("can start a thread").join() {
            Ok(result) => result,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

/// Compile a scene read from a file in `dir`: relative paths in it (height
/// field images) start there.
pub fn compile_in(src: &str, dir: &std::path::Path) -> Result<Scene, Error> {
    std::thread::scope(|s| {
        let worker = std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(s, || lower::with_scene_dir(dir, || compile_here(src)));
        match worker.expect("can start a thread").join() {
            Ok(result) => result,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

/// Compile a scene read from a file in `dir`, restricting relative image paths
/// (height fields) to remain inside `root`.
pub fn compile_in_sandbox(src: &str, dir: &std::path::Path, root: &std::path::Path) -> Result<Scene, Error> {
    std::thread::scope(|s| {
        let worker = std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(s, || {
            lower::with_scene_dir(dir, || lower::with_scene_root(root, || compile_here(src)))
        });
        match worker.expect("can start a thread").join() {
            Ok(result) => result,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

fn compile_here(src: &str) -> Result<Scene, Error> {
    lower::clear_textures();
    let scene = (|| {
        let toks = lexer::lex(src)?;
        let stmts = parser::parse(toks)?;
        let (root, _cleanup) = eval::eval_program_scoped(&stmts, eval::prelude())?;
        lower::lower(&root)
    })();
    // the scene holds the images it uses; don't keep them for the next compile
    lower::clear_textures();
    scene
}
