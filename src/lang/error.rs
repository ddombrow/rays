//! Errors with source locations, rendered with a snippet and caret so that
//! both humans and language models can see exactly what went wrong.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

#[derive(Debug, Clone)]
pub struct Error {
    pub span: Span,
    pub msg: String,
    pub hint: Option<String>,
}

impl Error {
    pub fn new(span: Span, msg: impl Into<String>) -> Self {
        Error { span, msg: msg.into(), hint: None }
    }

    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    /// Render as `file:line:col: error: msg` plus the offending source line.
    pub fn render(&self, file: &str, src: &str) -> String {
        let mut out = format!(
            "{file}:{}:{}: error: {}\n",
            self.span.line, self.span.col, self.msg
        );
        if let Some(text) = src.lines().nth(self.span.line.saturating_sub(1)) {
            let gutter = format!("{}", self.span.line);
            out += &format!("{gutter} | {text}\n");
            out += &format!(
                "{} | {}^\n",
                " ".repeat(gutter.len()),
                " ".repeat(self.span.col.saturating_sub(1))
            );
        }
        if let Some(h) = &self.hint {
            out += &format!("hint: {h}\n");
        }
        out
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.span.line, self.span.col, self.msg)
    }
}

/// Levenshtein distance, for "did you mean" suggestions.
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != *cb);
            cur.push(sub.min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Best close match for `word` among `options`, if any is close enough.
pub fn suggest<'a>(word: &str, options: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let limit = (word.len() / 3).max(1) + 1;
    options
        .into_iter()
        .map(|o| (distance(word, o), o))
        .filter(|(d, _)| *d <= limit)
        .min_by_key(|(d, _)| *d)
        .map(|(_, o)| o)
}
