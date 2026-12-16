//! The .ray scene language: lexer → parser → evaluator → lowering to IR.

pub mod ast;
pub mod error;
pub mod eval;
pub mod lexer;
pub mod lower;
pub mod parser;

use crate::scene::Scene;
pub use error::Error;

/// Compile scene source text into the scene IR.
pub fn compile(src: &str) -> Result<Scene, Error> {
    let toks = lexer::lex(src)?;
    let stmts = parser::parse(toks)?;
    let root = eval::eval_program(&stmts, eval::prelude())?;
    lower::lower(&root)
}
