// rays studio: the editor, render controls and message log. The page is
// rendered by Topcoat; this script adds the interactive parts.

const $ = (id) => document.getElementById(id);
const studio = $("studio");
const source = $("source");
const highlight = document.querySelector(".highlight");
const gutter = document.querySelector(".gutter");
const code = document.querySelector(".code");
const names = JSON.parse($("names").textContent);

let file = studio.dataset.file;
let saved = studio.dataset.exists === "1" ? source.value : null;
let error = null; // { line, col } of the current problem
let rendering = false;

// ---- syntax highlighting -------------------------------------------------

const BLOCKS = new Set(names.blocks);
const FUNCS = new Set(names.functions);
const KEYWORDS = new Set(["let", "set", "fn", "for", "in", "if", "else"]);
const CONSTS = new Set(["true", "false", "pi"]);
const TOKEN =
  /(\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$))|("(?:[^"\\\n]|\\.)*"?)|(#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b)|(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|([A-Za-z_]\w*)/g;

const escape = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

function colorize(text) {
  let out = "";
  let last = 0;
  for (const m of text.matchAll(TOKEN)) {
    out += escape(text.slice(last, m.index));
    const [tok, comment, string, hex, number, ident] = m;
    const span = (cls, extra = "") => `<span class="${cls}"${extra}>${escape(tok)}</span>`;
    if (comment) out += span("t-comment");
    else if (string) out += span("t-string");
    else if (hex) out += span("t-hex", ` style="text-decoration-color:${tok}"`);
    else if (number) out += span("t-number");
    else if (KEYWORDS.has(ident)) out += span("t-kw");
    else if (CONSTS.has(ident)) out += span("t-const");
    else if (FUNCS.has(ident) && text[m.index + tok.length] === "(") out += span("t-fn");
    else if (BLOCKS.has(ident)) out += span("t-block");
    else out += escape(tok);
    last = m.index + tok.length;
  }
  return out + escape(text.slice(last)) + "\n ";
}

const lineHeight = () => parseFloat(getComputedStyle(code.parentElement).getPropertyValue("--line"));
const pad = () => parseFloat(getComputedStyle(code.parentElement).getPropertyValue("--pad"));

function paint() {
  highlight.innerHTML = colorize(source.value);
  const lines = source.value.split("\n").length;
  let nums = "";
  for (let i = 1; i <= lines; i++) {
    nums += error?.line === i ? `<span class="err">${i}</span>\n` : `${i}\n`;
  }
  gutter.innerHTML = nums;
  code.querySelectorAll(".squiggle, .err-line").forEach((e) => e.remove());
  if (error) {
    const lh = lineHeight();
    const band = document.createElement("div");
    band.className = "err-line";
    band.style.top = `${pad() + (error.line - 1) * lh}px`;
    highlight.append(band);
    const sq = document.createElement("div");
    sq.className = "squiggle";
    // monospace: columns are character widths
    const lineText = source.value.split("\n")[error.line - 1] ?? "";
    const rest = lineText.slice(error.col - 1).match(/^\S+/)?.[0].length ?? 1;
    sq.style.top = `${pad() + error.line * lh - 3}px`;
    sq.style.left = `calc(0.75em + ${error.col - 1}ch)`;
    sq.style.width = `${Math.max(1, rest)}ch`;
    highlight.append(sq);
  }
  scrollSync();
  $("dirty").hidden = source.value === saved;
}

function scrollSync() {
  highlight.style.transform = `translate(${-source.scrollLeft}px, ${-source.scrollTop}px)`;
  gutter.scrollTop = source.scrollTop;
}

source.addEventListener("scroll", scrollSync);

// ---- editing keys ----------------------------------------------------------

const insert = (text) => document.execCommand("insertText", false, text);

source.addEventListener("keydown", (e) => {
  const { selectionStart: at, value } = source;
  if (e.key === "Tab" && !e.ctrlKey && !e.metaKey) {
    e.preventDefault();
    if (!e.shiftKey) insert("  ");
  } else if (e.key === "Enter" && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
    e.preventDefault();
    const lineStart = value.lastIndexOf("\n", at - 1) + 1;
    const indent = value.slice(lineStart, at).match(/^\s*/)[0];
    const opens = /[{[(]\s*$/.test(value.slice(lineStart, at));
    insert("\n" + indent + (opens ? "  " : ""));
  } else if (e.key === "}" ) {
    const lineStart = value.lastIndexOf("\n", at - 1) + 1;
    if (/^\s{2,}$/.test(value.slice(lineStart, at))) {
      source.setSelectionRange(at - 2, at);
    }
  }
});

// ---- messages --------------------------------------------------------------

const messages = $("messages");

function log(kind, text, where) {
  const row = document.createElement("div");
  row.className = "msg";
  const time = document.createElement("span");
  time.className = "time";
  time.textContent = new Date().toLocaleTimeString([], { hour12: false });
  const body = document.createElement("span");
  body.className = kind;
  body.textContent = text;
  row.append(time, body);
  if (where) {
    const link = document.createElement("a");
    link.textContent = `line ${where.line}`;
    link.addEventListener("click", () => goTo(where.line, where.col));
    row.append(link);
  }
  messages.append(row);
  messages.scrollTop = messages.scrollHeight;
}

function goTo(line, col) {
  const lines = source.value.split("\n");
  const offset = lines.slice(0, line - 1).reduce((n, l) => n + l.length + 1, 0) + col - 1;
  source.focus();
  source.setSelectionRange(offset, offset);
  source.scrollTop = Math.max(0, (line - 6) * lineHeight());
  scrollSync();
}

$("clear").addEventListener("click", () => (messages.innerHTML = ""));

// ---- talking to the server ---------------------------------------------

async function post(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${url}: ${res.status} ${await res.text()}`);
  return res.json();
}

function showCheck(result) {
  const bar = $("check");
  error = result.error ? { line: result.error.line, col: result.error.col } : null;
  if (result.error) {
    const hint = result.error.hint ? ` — ${result.error.hint}` : "";
    bar.innerHTML = "";
    const a = document.createElement("a");
    a.className = "cursor-pointer text-destructive";
    a.textContent = `${result.error.line}:${result.error.col}  ${result.error.message}${hint}`;
    a.addEventListener("click", () => goTo(result.error.line, result.error.col));
    bar.append(a);
    bar.title = result.error.text;
  } else {
    const warn = result.warnings.length ? `  ·  ${result.warnings.length} warning(s): ${result.warnings.join("; ")}` : "";
    bar.textContent = `✓ ${result.summary}${warn}`;
    bar.title = bar.textContent;
  }
  paint();
}

let checkTimer;
let checkSeq = 0;
source.addEventListener("input", () => {
  paint();
  clearTimeout(checkTimer);
  checkTimer = setTimeout(async () => {
    const seq = ++checkSeq;
    try {
      const result = await post("/api/check", { file, source: source.value });
      if (seq === checkSeq) showCheck(result);
    } catch (e) {
      $("check").textContent = String(e);
    }
  }, 300);
});

async function save() {
  try {
    const text = source.value;
    const result = await post("/api/save", { file, source: text });
    log(result.ok ? "ok" : "error", result.message);
    if (!result.ok) return;
    saved = text;
    paint();
    if (studio.dataset.exists !== "1") location.reload(); // show it in the file list
  } catch (e) {
    log("error", String(e));
  }
}

// CPU, GPU or Cycles, remembered per browser
const engine = $("engine");
{
  const old = localStorage.getItem("rays.gpu"); // before the engine menu
  const want = localStorage.getItem("rays.engine") ?? (old === "0" ? "cpu" : "gpu");
  const option = [...engine.options].find((o) => o.value === want && !o.disabled);
  if (option) engine.value = want;
}
engine.addEventListener("change", () => localStorage.setItem("rays.engine", engine.value));

async function render(preview) {
  try {
    const result = await post("/api/render", { file, source: source.value, preview, engine: engine.value });
    showCheck(result);
    if (result.error) {
      log("error", result.error.text, result.error);
      return;
    }
    log("", `${file}: ${result.summary}`);
    for (const w of result.warnings) log("warning", `warning: ${w}`);
  } catch (e) {
    log("error", String(e));
  }
}

$("save").addEventListener("click", save);
$("render").addEventListener("click", () => render(false));
$("preview").addEventListener("click", () => render(true));
$("stop").addEventListener("click", () => post("/api/stop", {}));

document.addEventListener("keydown", (e) => {
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key === "s") {
    e.preventDefault();
    save();
  } else if (mod && e.key === "Enter") {
    e.preventDefault();
    render(e.shiftKey);
  } else if (e.key === "Escape" && rendering) {
    post("/api/stop", {});
  }
});

$("new-file").addEventListener("click", () => {
  const name = prompt("New scene file (inside the workspace):", "scenes/untitled.ray");
  if (!name) return;
  location.href = `/?file=${encodeURIComponent(name.endsWith(".ray") ? name : name + ".ray")}`;
});

window.addEventListener("beforeunload", (e) => {
  if (source.value !== saved) e.preventDefault();
});

// ---- the render window -----------------------------------------------------

const image = $("image");
let shownFrame = 0;
let wantedFrame = 0;
let loading = false;
let lastJob = 0;
let lastState = "idle";

function loadImage() {
  if (loading || shownFrame >= wantedFrame) return;
  loading = true;
  const frame = wantedFrame;
  const next = new Image();
  next.onload = () => {
    image.src = next.src;
    image.hidden = false;
    $("placeholder").hidden = true;
    shownFrame = frame;
    loading = false;
    loadImage();
  };
  next.onerror = () => {
    loading = false;
  };
  next.src = `/api/image.png?frame=${frame}`;
}

image.addEventListener("click", () => image.classList.toggle("actual"));

// The pane shows this file's renders only; until there is one, the last
// render saved next to the scene (`scene.png`), if any.
let savedShown = false;
const savedImage = new Image();
savedImage.onload = () => {
  if (wantedFrame > 0) return; // this file has a live render: show that
  image.src = savedImage.src;
  image.hidden = false;
  $("placeholder").hidden = true;
  savedShown = true;
  if (!rendering) $("render-status").textContent = "last saved render";
  const dl = $("download");
  dl.hidden = false;
  dl.href = savedImage.src;
  dl.download = file.split("/").pop().replace(/\.ray$/, ".png");
};
savedImage.src = `/api/saved.png?file=${encodeURIComponent(file)}&t=${Date.now()}`;

const events = new EventSource("/api/events");
events.addEventListener("status", (e) => {
  const s = JSON.parse(e.data);
  rendering = s.state === "rendering" || s.state === "denoising";
  $("stop").hidden = !rendering;
  $("busy").hidden = !rendering;
  const percent = s.total ? (100 * s.done) / s.total : 0;
  $("progress").value = rendering ? percent : 0;
  const what = s.state === "denoising" ? "denoising" : s.state === "rendering" ? `${Math.round(percent)}%` : s.state;
  const on = s.device ? ` · ${s.device}` : "";
  const ours = s.state !== "idle" && s.file === file;
  if (ours) {
    $("render-status").textContent = `${what} · ${s.width}×${s.height}${on} · ${s.seconds.toFixed(1)}s`;
    wantedFrame = s.frame;
    loadImage();
    const dl = $("download");
    dl.hidden = rendering;
    dl.href = "/api/image.png";
    dl.download = (s.file ?? "render.ray").split("/").pop().replace(/\.ray$/, ".png");
  } else if (rendering) {
    // another scene renders in the background; Stop still stops it
    $("render-status").textContent = `${what} · rendering ${s.file ?? "another scene"}${on}`;
  } else {
    $("render-status").textContent = savedShown ? "last saved render" : "";
  }
  // report each job's end once (not the one already finished when the page loaded)
  const ended = ["done", "stopped", "failed"].includes(s.state);
  if (ours && ended && s.job === lastJob && lastState !== s.state) {
    const kind = s.state === "done" ? "ok" : s.state === "failed" ? "error" : "";
    log(kind, `${s.state} in ${s.seconds.toFixed(1)}s${s.message ? ": " + s.message : ""}`);
  }
  lastJob = s.job;
  lastState = s.state;
});
events.addEventListener("error", () => {
  $("render-status").textContent = "lost connection to the studio server; retrying…";
});

// ---- resizable render pane -------------------------------------------------

$("splitter").addEventListener("pointerdown", (e) => {
  const pane = $("render-pane");
  const right = pane.getBoundingClientRect().right;
  e.target.setPointerCapture(e.pointerId);
  const move = (ev) => (pane.style.width = `${Math.max(256, right - ev.clientX)}px`);
  e.target.addEventListener("pointermove", move);
  e.target.addEventListener("pointerup", () => e.target.removeEventListener("pointermove", move), { once: true });
});

paint();
source.dispatchEvent(new Event("input"));
