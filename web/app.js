"use strict";

// ---- small helpers ---------------------------------------------------------

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).error || msg; } catch (_) {}
    throw new Error(msg);
  }
  const ct = res.headers.get("content-type") || "";
  return ct.includes("application/json") ? res.json() : res;
}

const $ = (id) => document.getElementById(id);
function esc(s) {
  return (s || "").replace(/[&<>"]/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
function fmtTime(ms) {
  const s = Math.max(0, Math.round(ms / 1000));
  return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
}
function toast(msg, ms = 3200) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}

// ---- state -----------------------------------------------------------------

const state = {
  recording: false,
  recordStart: 0,
  levelTimer: null,
  timerTimer: null,
  currentId: null,
  currentDetail: null,
  saveTimers: {},
  paused: false,
  levels: [],
  // The open recording script (GET /api/script), or null: while one is open, every recording is
  // saved as its current line's take. The backend decides everything; this only renders it.
  script: null,
  markers: [],
  // Dictation language for the NEXT recording/import (each recording keeps its own).
  language: "en",
  // Configured models: [{id, default_for: [lang], kind}] (from /api/status).
  models: [],
  languages: [
    { code: "en", label: "English" },
    { code: "no", label: "Norsk (bokmål)" },
    { code: "nn", label: "Nynorsk" },
  ],
  // Whether the user actually typed into each layer. A layer is persisted/handed off ONLY if truly
  // edited — never because a textarea was merely prefilled with a fallback (that silently created a
  // spurious editorial revision holding stale raw text).
  dirty: { verbatim: false, editorial: false },
};

// Strip surrounding punctuation (matches the server's core()) for word matching.
function coreWord(s) {
  return (s || "").replace(/^[.,!?;:"'()]+|[.,!?;:"'()]+$/g, "").toLowerCase();
}

// ---- dictation language ------------------------------------------------------

const LANG_KEY = "dictaphone.language";

function langLabel(code) {
  const l = state.languages.find((x) => x.code === code);
  return l ? l.label : code;
}

function langBadge(code) {
  return '<span class="badge badge-lang" title="' + esc(langLabel(code || "en")) + '">' +
    esc((code || "en").toUpperCase()) + "</span>";
}

// Remember the choice per browser (a convenience only — the server default applies otherwise).
function savedLanguage() {
  try { return localStorage.getItem(LANG_KEY); } catch (_) { return null; }
}

function setLanguage(code, announce) {
  if (!state.languages.some((l) => l.code === code)) return;
  state.language = code;
  // Only a choice the owner makes (toggle, key L) is remembered. Until then the server's default
  // (DICTAPHONE_LANG / --lang) applies — startup must not persist its own fallback over it.
  if (announce) { try { localStorage.setItem(LANG_KEY, code); } catch (_) {} }
  document.querySelectorAll("#lang-toggle button").forEach((b) => {
    const on = b.dataset.lang === code;
    b.classList.toggle("active", on);
    b.setAttribute("aria-pressed", on ? "true" : "false");
    b.title = langLabel(b.dataset.lang);
  });
  if (announce) toast("Next recording: " + langLabel(code));
}

function cycleLanguage() {
  const codes = state.languages.map((l) => l.code);
  setLanguage(codes[(codes.indexOf(state.language) + 1) % codes.length], true);
}

// Highlight flagged words by tokenizing (not string.replace): marks EVERY occurrence, never nests
// <mark> tags, and is immune to regex/`$` metacharacters in the text.
function renderSegmentHTML(text, wordFlags) {
  const flagged = {};
  wordFlags.forEach((f) => {
    const key = coreWord((f.snippet || "").split(" ")[0]);
    if (key && !(key in flagged)) flagged[key] = f.kind;
  });
  return text
    .split(/(\s+)/)
    .map((p) => {
      if (p === "" || /^\s+$/.test(p)) return esc(p);
      const kind = flagged[coreWord(p)];
      return kind ? '<mark class="' + kind + '">' + esc(p) + "</mark>" : esc(p);
    })
    .join("");
}

// ---- status + devices ------------------------------------------------------

async function loadStatus() {
  try {
    const s = await api("/api/status");
    if (Array.isArray(s.languages) && s.languages.length) state.languages = s.languages;
    const saved = savedLanguage();
    setLanguage(state.languages.some((l) => l.code === saved) ? saved : (s.default_language || "en"));
    const badge = $("engine-badge");
    state.models = Array.isArray(s.models) ? s.models : [];
    const serving = state.models
      .filter((m) => (m.default_for || []).length)
      .map((m) => m.default_for.map((l) => l.toUpperCase()).join("/") + " " + m.id);
    badge.textContent = "engine: " + s.engine_kind + (serving.length ? " · " + serving.join(" · ") : " / " + s.engine.model);
    badge.title = state.models.map((m) => m.id + " (" + m.kind + ")" + (m.path ? " — " + m.path : "")).join("\n");
    badge.className = "badge " + (s.engine_kind === "fake" ? "badge-warn" : "badge-muted");
    if (s.engine_kind === "fake") {
      $("record-hint").textContent =
        "Running the FAKE engine (no model installed yet) — transcripts are placeholder text. Recording, review and handoff all work.";
    }
    if (s.memory_warning) {
      // The voice memory file was unreadable at startup and was set aside untouched — say so loudly.
      $("record-hint").textContent = "⚠ " + s.memory_warning;
      $("record-hint").classList.add("warning");
      toast(s.memory_warning, 15000);
    }
  } catch (e) { /* ignore */ }
}

async function loadDevices() {
  try {
    const devices = await api("/api/devices");
    const sel = $("device-select");
    sel.innerHTML = "";
    if (devices.length === 0) {
      sel.innerHTML = '<option value="">(no input devices)</option>';
      return;
    }
    devices.forEach((d, i) => {
      const o = document.createElement("option");
      o.value = d;
      o.textContent = i === 0 ? d + "  (default)" : d;
      sel.appendChild(o);
    });
  } catch (e) { toast("Could not list devices: " + e.message); }
}

// ---- recording -------------------------------------------------------------

async function startRecording() {
  const device_name = $("device-select").value || null;
  try {
    await api("/api/record/start", {
      method: "POST",
      body: JSON.stringify({ device_name, language: state.language }),
    });
    toast("Recording (" + langLabel(state.language) + ")…");
    state.recording = true;
    state.recordStart = Date.now();
    const btn = $("record-btn");
    btn.textContent = "■ Stop";
    btn.classList.add("recording");
    state.paused = false;
    state.levels = [];
    $("pause-btn").textContent = "⏸ Pause";
    $("pause-btn").classList.remove("paused", "hidden");
    $("cancel-btn").classList.remove("hidden");
    $("timer").classList.remove("hidden");
    $("meter").classList.remove("hidden");
    $("wave").classList.remove("hidden");
    state.levelTimer = setInterval(pollLevel, 150);
    state.timerTimer = setInterval(() => {
      $("timer").textContent = fmtTime(Date.now() - state.recordStart);
    }, 250);
  } catch (e) { toast("Start failed: " + e.message); }
}

async function stopRecording() {
  try {
    const r = await api("/api/record/stop", { method: "POST" });
    resetRecordUI();
    // With a script open the recording is the current line's take: save it and stay in the flow
    // (the review panel would pull the eye away from the next line).
    if (r && r.id && state.script && state.script.current) {
      await takeScriptLine(r.id);
      await refreshList();
      return;
    }
    await refreshList();
    if (r && r.id) openRecording(r.id);
  } catch (e) { toast("Stop failed: " + e.message); resetRecordUI(); }
}

async function cancelRecording() {
  try { await api("/api/record/cancel", { method: "POST" }); } catch (_) {}
  resetRecordUI();
  refreshList();
}

async function importFile(file) {
  if (!file) return;
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  toast("Importing " + file.name + " …", 60000);
  try {
    const res = await fetch(
      "/api/import?ext=" + encodeURIComponent(ext) + "&name=" + encodeURIComponent(file.name) +
        "&language=" + encodeURIComponent(state.language),
      { method: "POST", body: file }
    );
    if (!res.ok) {
      let m = res.statusText;
      try { m = (await res.json()).error || m; } catch (_) {}
      throw new Error(m);
    }
    const r = await res.json();
    toast("Imported — transcribing…");
    await refreshList();
    openRecording(r.id);
  } catch (e) { toast("Import failed: " + e.message); }
}

function resetRecordUI() {
  state.recording = false;
  clearInterval(state.levelTimer);
  clearInterval(state.timerTimer);
  const btn = $("record-btn");
  btn.textContent = "● Record";
  btn.classList.remove("recording");
  $("pause-btn").classList.add("hidden");
  $("cancel-btn").classList.add("hidden");
  $("timer").classList.add("hidden");
  $("meter").classList.add("hidden");
  $("wave").classList.add("hidden");
  $("meter-fill").style.width = "0%";
}

async function pollLevel() {
  try {
    const l = await api("/api/level");
    if (!l.recording) { return; }
    state.paused = l.paused;
    const pb = $("pause-btn");
    pb.textContent = l.paused ? "▶ Resume" : "⏸ Pause";
    pb.classList.toggle("paused", l.paused);
    $("meter-fill").style.width = Math.min(100, Math.round(l.level * 140)) + "%";
    state.levels.push(l.paused ? 0 : l.level);
    if (state.levels.length > 400) state.levels.shift();
    drawWave();
  } catch (_) {}
}

async function togglePause() {
  if (!state.recording) return;
  try {
    await api(state.paused ? "/api/record/resume" : "/api/record/pause", { method: "POST" });
  } catch (e) { toast(e.message); }
}

function drawWave() {
  const c = $("wave");
  const ctx = c.getContext("2d");
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const n = state.levels.length;
  if (!n) return;
  const bw = 3, gap = 1, maxBars = Math.floor(w / (bw + gap));
  const start = Math.max(0, n - maxBars);
  ctx.fillStyle = state.paused ? "#e0a53b" : "#43c59e";
  for (let i = start; i < n; i++) {
    const lvl = Math.min(1, state.levels[i] * 1.4);
    const bh = Math.max(1, lvl * (h - 2));
    ctx.fillRect((i - start) * (bw + gap), (h - bh) / 2, bw, bh);
  }
}

// ---- recordings list -------------------------------------------------------

const PROCESSING = ["recording", "recorded", "normalizing", "transcribing", "post_processing"];

async function refreshList() {
  let items;
  try { items = await api("/api/recordings"); } catch (_) { return; }
  const ul = $("recording-list");
  $("list-empty").classList.toggle("hidden", items.length > 0);
  ul.innerHTML = "";
  items.forEach((m) => {
    const li = document.createElement("li");
    if (m.id === state.currentId) li.classList.add("active");
    const when = new Date(m.created_at).toLocaleString();
    const flags = (m.flags || []).length;
    const q = [];
    if (m.quality && m.quality.near_silent) q.push('<span class="badge badge-warn">near-silent</span>');
    if (m.quality && m.quality.clipped) q.push('<span class="badge badge-danger">clipped</span>');
    li.innerHTML =
      '<div class="rec-title"><span>' + when + "</span>" +
      '<span class="rec-badges">' + langBadge(m.language) +
      '<span class="badge badge-state state-' + m.state + '">' + m.state.replace(/_/g, " ") + "</span></span></div>" +
      '<div class="rec-sub">' +
      "<span>" + fmtTime((m.quality && m.quality.duration_ms) || 0) + "</span>" +
      (flags ? '<span class="badge badge-muted">' + flags + " flags</span>" : "") +
      q.join("") +
      "</div>";
    li.onclick = () => openRecording(m.id);
    ul.appendChild(li);
  });

  // keep an open, still-processing recording fresh
  if (state.currentId && state.currentDetail) {
    if (PROCESSING.includes(state.currentDetail.meta.state)) openRecording(state.currentId, true);
    else if ((state.currentDetail.compare_pending || []).length) refreshCompare(state.currentId);
  }
}

// While only a comparison runs, refresh just the Models tab. Re-rendering the whole review would
// reset the editors and the "Send from" choice under the owner's typing.
async function refreshCompare(id) {
  try {
    const detail = await api("/api/recordings/" + id);
    if (state.currentId !== id || !state.currentDetail) return;
    state.currentDetail.alternates = detail.alternates;
    state.currentDetail.compare_pending = detail.compare_pending;
    renderCompare(state.currentDetail);
  } catch (_) { /* the next poll tries again */ }
}

// Save what the owner typed before the editors show something else (another recording, or a
// transcript replaced by re-transcribe): a pending autosave must land on the recording it was for.
async function flushPendingSaves() {
  for (const kind of ["verbatim", "editorial"]) {
    if (!state.saveTimers[kind]) continue;
    clearTimeout(state.saveTimers[kind]);
    state.saveTimers[kind] = null;
    if (state.dirty[kind]) await saveRevision(kind);
  }
}

// ---- review ----------------------------------------------------------------

async function openRecording(id, silent) {
  if (state.currentId && state.currentId !== id) await flushPendingSaves();
  state.currentId = id;
  try {
    const detail = await api("/api/recordings/" + id);
    state.currentDetail = detail;
    renderReview(detail);
  } catch (e) {
    // If the server no longer knows this recording (e.g. it restarted underneath us), drop the
    // stale panel instead of freezing on the last-seen state forever.
    if (/not found/i.test(e.message)) {
      $("review-panel").classList.add("hidden");
      state.currentId = null;
      state.currentDetail = null;
      if (!silent) toast("That recording no longer exists on the server.");
      return;
    }
    if (!silent) toast("Open failed: " + e.message);
  }
  if (!silent) document.querySelectorAll(".recording-list li").forEach((li) => li.classList.remove("active"));
}

function renderReview(d) {
  const panel = $("review-panel");
  panel.classList.remove("hidden");
  const m = d.meta;
  $("review-title").textContent = "Recording " + m.id.slice(0, 8);

  const badges = [];
  badges.push('<span class="badge badge-state state-' + m.state + '">' + m.state.replace(/_/g, " ") + "</span>");
  badges.push(langBadge(m.language));
  if (m.transcribe_ms != null) badges.push('<span class="badge badge-muted">' + (m.transcribe_ms / 1000).toFixed(1) + "s</span>");
  if (m.engine) badges.push('<span class="badge badge-muted" title="' + esc(m.engine.model) + '">' + esc(m.engine.model_id || m.engine.model) + "</span>");
  if (m.quality && m.quality.near_silent) badges.push('<span class="badge badge-warn">near-silent</span>');
  if (m.quality && m.quality.clipped) badges.push('<span class="badge badge-danger">clipped</span>');
  $("review-badges").innerHTML = badges.join("");

  const body = $("review-body");
  const status = $("review-status");
  if (PROCESSING.includes(m.state)) {
    body.classList.add("hidden");
    status.textContent = m.state === "transcribing" ? "Transcribing…" : "Processing…";
    return;
  }
  if (m.state === "failed") {
    body.classList.add("hidden");
    status.innerHTML = "Failed: " + esc(m.failure_reason || "unknown") +
      ' &nbsp; <button class="btn btn-ghost" onclick="retryRec(\'' + m.id + '\')">Retry</button>';
    return;
  }
  status.textContent = "";
  body.classList.remove("hidden");

  renderRawSegments(d);
  renderFlags(d);
  renderCompare(d);

  // Re-rendering the SAME recording keeps what the owner has typed but not yet saved, and the
  // "Send from" layer they picked; a different recording starts clean.
  const same = state.renderedId === d.meta.id;
  state.renderedId = d.meta.id;
  if (!same) {
    state.dirty = { verbatim: false, editorial: false }; // prefill is not a real edit
    state.layerChosen = false;
  }
  const vt = $("verbatim-text");
  if (!state.dirty.verbatim) vt.value = d.verbatim != null ? d.verbatim : (d.raw_text || "");
  const et = $("editorial-text");
  if (!state.dirty.editorial) et.value = d.editorial != null ? d.editorial : (d.verbatim != null ? d.verbatim : (d.raw_text || ""));

  const layer = $("approve-layer");
  if (!state.layerChosen) layer.value = d.editorial != null ? "editorial" : (d.verbatim != null ? "verbatim" : "raw");
}

function renderRawSegments(d) {
  const flags = d.meta.flags || [];
  const bySeg = {};
  flags.forEach((f) => {
    if (f.segment_index == null) return;
    (bySeg[f.segment_index] = bySeg[f.segment_index] || []).push(f);
  });
  const wrap = $("raw-segments");
  wrap.innerHTML = "";
  d.segments.forEach((seg) => {
    const segFlags = bySeg[seg.index] || [];
    const cls = [];
    if (segFlags.some((f) => f.kind === "silence")) cls.push("silence");
    if (segFlags.some((f) => f.kind === "low_confidence")) cls.push("low_confidence");

    // mark high-impact word snippets inside the segment text (every occurrence, no nested marks)
    const wordFlags = segFlags.filter((f) =>
      ["number", "date", "negation", "glossary_term", "repetition"].includes(f.kind)
    );
    const html = renderSegmentHTML(seg.text.trim(), wordFlags);

    const div = document.createElement("div");
    div.className = "segment " + cls.join(" ");
    div.id = "seg-" + seg.index;
    div.innerHTML =
      '<button class="seg-play" onclick="playSeg(' + seg.t0_ms + "," + seg.t1_ms + ')">▶ ' +
      fmtTime(seg.t0_ms) + "</button>" +
      '<span class="seg-conf">' + Math.round(seg.avg_prob * 100) + "%</span>" +
      html;
    wrap.appendChild(div);
  });
}

function renderFlags(d) {
  const flags = d.meta.flags || [];
  $("flag-count").textContent = flags.length;
  const ul = $("flag-list");
  ul.innerHTML = "";
  const order = ["wrong_language", "language_unchecked", "silence", "correction", "low_confidence", "negation", "number", "date", "glossary_term", "repetition"];
  const groups = {};
  flags.forEach((f) => { (groups[f.kind] = groups[f.kind] || []).push(f); });
  order.filter((k) => groups[k]).forEach((k) => {
    const head = document.createElement("li");
    head.className = "flag-group-head";
    head.innerHTML = "<span>" + k.replace(/_/g, " ") + "</span><span>" + groups[k].length + "</span>";
    ul.appendChild(head);
    groups[k].forEach((f) => {
      const li = document.createElement("li");
      li.innerHTML =
        '<span class="flag-chip ' + f.kind + '">' + f.kind.replace(/_/g, " ") + "</span>" +
        esc(f.snippet) +
        '<span class="flag-note">' + esc(f.note) + "</span>";
      li.onclick = () => {
        const seg = d.segments.find((s) => s.index === f.segment_index);
        const el = $("seg-" + f.segment_index);
        if (el) { el.scrollIntoView({ behavior: "smooth", block: "center" }); el.style.outline = "1px solid var(--accent)"; setTimeout(() => (el.style.outline = ""), 1200); }
        if (seg) playSeg(seg.t0_ms, seg.t1_ms);
      };
      if (f.kind === "wrong_language" && f.replacement) {
        const rt = document.createElement("button");
        rt.className = "apply-btn wrong-lang-btn";
        rt.textContent = "Re-transcribe as " + f.replacement.toUpperCase();
        rt.title = "transcribe this recording again as " + langLabel(f.replacement);
        rt.onclick = (ev) => { ev.stopPropagation(); retranscribeAs(f.replacement); };
        li.appendChild(rt);
      }
      if (f.kind === "correction" && f.replacement) {
        const ap = document.createElement("button");
        ap.className = "apply-btn";
        ap.textContent = "Apply";
        ap.title = "replace in Verbatim: " + f.snippet + " → " + f.replacement;
        ap.onclick = (ev) => { ev.stopPropagation(); applySuggestion(f.snippet, f.replacement); };
        li.appendChild(ap);
      }
      ul.appendChild(li);
    });
  });
}

// ---- engines: models and resident servers --------------------------------------

function engineRow(m) {
  const r = m.resident;
  const serves = (m.default_for || []).map((l) => l.toUpperCase()).join("/") || "compare only";
  let state = m.kind;
  let detail = "";
  let action = "";
  if (r) {
    state = r.phase + " (" + r.device + ")";
    const bits = [];
    if (r.load_ms != null && r.phase === "ready") bits.push("loaded in " + (r.load_ms / 1000).toFixed(1) + " s");
    if (r.requests) bits.push(r.requests + " served");
    if (r.idle_secs != null && r.phase === "ready") bits.push("idle " + Math.round(r.idle_secs / 60) + " min");
    if (r.vram_used_mb != null) bits.push("VRAM ≈" + r.vram_used_mb + " MB (est. " + r.vram_estimate_mb + ")");
    else if (r.vram_estimate_mb != null) bits.push("VRAM est. " + r.vram_estimate_mb + " MB");
    if (r.phase === "starting" && r.pid != null) bits.unshift("loading · pid " + r.pid);
    if (r.reason) bits.push(r.reason);
    detail = bits.join(" · ");
    if (r.phase === "ready") action = '<button class="btn btn-ghost engine-btn" data-act="unload" data-id="' + esc(m.id) + '">Unload</button>';
    // A load can take minutes (a cold model from a hard disk): it can be cancelled, freeing the card.
    else if (r.phase === "starting") action = '<button class="btn btn-ghost engine-btn" data-act="unload" data-id="' + esc(m.id) + '">Cancel load</button>';
    else action = '<button class="btn btn-ghost engine-btn" data-act="load" data-id="' + esc(m.id) + '">Load</button>';
  }
  return '<div class="engine-row phase-' + esc(r ? r.phase : m.kind) + '"><b>' + esc(m.id) + "</b>" +
    '<span class="badge badge-muted">' + esc(serves) + "</span>" +
    '<span class="engine-state">' + esc(state) + "</span>" +
    '<span class="hint">' + esc(detail) + "</span>" + action + "</div>";
}

function renderEngines() {
  const list = $("engines-list");
  list.innerHTML = state.models.length ? state.models.map(engineRow).join("") : '<p class="empty">No models configured.</p>';
  list.querySelectorAll(".engine-btn").forEach((b) => {
    b.onclick = async () => {
      try {
        await api("/api/engines/" + encodeURIComponent(b.dataset.id) + "/" + b.dataset.act, { method: "POST" });
        toast((b.dataset.act === "load" ? "Loading " : b.textContent === "Cancel load" ? "Cancelled loading " : "Unloaded ") + b.dataset.id);
      } catch (e) { toast(b.dataset.act + " failed: " + e.message); }
      refreshEngines();
    };
  });
}

async function refreshEngines() {
  try {
    const s = await api("/api/status");
    state.models = Array.isArray(s.models) ? s.models : [];
    renderEngines();
  } catch (_) {}
}

// ---- models: read-only compare ------------------------------------------------

// Word cores of a text (same normalization as elsewhere) with the original words kept for display.
function wordsOf(text) {
  return (text || "").split(/\s+/).filter(Boolean).map((w) => ({ w, k: coreWord(w) }));
}

// Mark the words of `alt` that are not in the longest common subsequence with `base` (LCS on word cores).
function diffHTML(base, alt) {
  const a = wordsOf(base), b = wordsOf(alt);
  const n = a.length, m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--)
      dp[i][j] = a[i].k === b[j].k ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const keep = new Array(m).fill(false);
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i].k === b[j].k) { keep[j] = true; i++; j++; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) i++;
    else j++;
  }
  return b.map((x, k) => (keep[k] ? esc(x.w) : '<mark class="diff">' + esc(x.w) + "</mark>")).join(" ");
}

function pct(p) { return p == null ? "—" : Math.round(p * 100) + "%"; }

function renderCompare(d) {
  const m = d.meta;
  const primary = (m.engine && (m.engine.model_id || m.engine.model)) || "?";
  const pending = d.compare_pending || [];
  const others = state.models.filter((x) => x.id !== primary);
  const btn = $("compare-btn");
  btn.disabled = pending.length > 0 || others.length === 0 || !d.raw_text;
  $("compare-status").textContent =
    others.length === 0 ? "Only one model is configured — add models to compare (DICTAPHONE_MODELS)."
    : pending.length ? "Running: " + pending.join(", ") + " …"
    : "";

  // The same measure the server gives each alternate: the mean over every token.
  const tokProbs = (d.segments || []).flatMap((s) => (s.tokens || []).map((k) => k.prob));
  const rawConf = tokProbs.length ? tokProbs.reduce((x, y) => x + y, 0) / tokProbs.length : null;
  const cards = [
    '<div class="compare-card primary"><div class="compare-head"><b>' + esc(primary) + "</b>" +
      '<span class="badge badge-muted">Raw</span>' +
      '<span class="hint">' + (m.transcribe_ms != null ? (m.transcribe_ms / 1000).toFixed(1) + " s · " : "") + "confidence " + pct(rawConf) + "</span></div>" +
      '<div class="compare-text">' + esc(d.raw_text || "") + "</div></div>",
  ];
  (d.alternates || []).forEach((a) => {
    const body = a.error
      ? '<div class="compare-text error">failed: ' + esc(a.error) + "</div>"
      : '<div class="compare-text">' + diffHTML(d.raw_text || "", a.text || "") + "</div>";
    cards.push(
      '<div class="compare-card"><div class="compare-head"><b>' + esc(a.model_id) + "</b>" +
        '<span class="hint">' + (a.transcribe_ms != null ? (a.transcribe_ms / 1000).toFixed(1) + " s · " : "") + "confidence " + pct(a.avg_prob) + "</span>" +
        (a.text ? '<button class="btn btn-ghost use-alt" data-model="' + esc(a.model_id) + '">Use in Verbatim</button>' : "") +
        "</div>" + body + "</div>");
  });
  pending.forEach((p) => cards.push('<div class="compare-card pending"><b>' + esc(p) + '</b> <span class="hint">transcribing…</span></div>'));
  const list = $("compare-list");
  list.innerHTML = cards.join("");
  list.querySelectorAll(".use-alt").forEach((b) => {
    b.onclick = () => useAlternate(b.dataset.model);
  });
}

async function compareModels() {
  const id = state.currentId;
  if (!id) return;
  try {
    const r = await api("/api/recordings/" + id + "/compare", { method: "POST", body: "{}" });
    toast("Comparing with " + r.queued.join(", ") + " …");
    openRecording(id, true);
  } catch (e) { toast("Compare failed: " + e.message); }
}

// Adopting another model's text is a real edit of the Verbatim layer: on save, its differences
// from Raw are learned as corrections — so ask first.
function useAlternate(modelId) {
  const a = ((state.currentDetail && state.currentDetail.alternates) || []).find((x) => x.model_id === modelId);
  if (!a || !a.text) return;
  if (!confirm("Replace the Verbatim text with " + modelId + "'s transcript?\n\nOnly do this if it is what you actually said: when saved, its differences from Raw are learned as corrections.")) return;
  switchTab("verbatim");
  $("verbatim-text").value = a.text;
  scheduleSave("verbatim");
  toast("Verbatim now holds " + modelId + "'s transcript — review it before approving.");
}

// ---- segment playback ------------------------------------------------------

function playSeg(t0, t1) {
  const player = $("player");
  const src = "/api/recordings/" + state.currentId + "/audio";
  if (!player.src.endsWith(src)) player.src = src;
  player.currentTime = t0 / 1000;
  player.play();
  clearTimeout(playSeg._t);
  playSeg._t = setTimeout(() => player.pause(), Math.max(200, t1 - t0));
}

// ---- autosave --------------------------------------------------------------

function scheduleSave(kind) {
  state.dirty[kind] = true;
  clearTimeout(state.saveTimers[kind]);
  const ind = $(kind + "-saved");
  ind.textContent = "editing…";
  state.saveTimers[kind] = setTimeout(() => { state.saveTimers[kind] = null; saveRevision(kind); }, 700);
}

async function saveRevision(kind) {
  const id = state.currentId;
  if (!id) return;
  const text = $(kind + "-text").value;
  const ind = $(kind + "-saved");
  try {
    await api("/api/recordings/" + id + "/" + kind, { method: "PUT", body: JSON.stringify({ text }) });
    ind.textContent = "saved ✓";
    if (state.currentId === id && state.currentDetail) state.currentDetail[kind] = text;
    // Saved and not edited since: the server's copy is the truth again.
    if (state.currentId === id && $(kind + "-text").value === text && !state.saveTimers[kind]) state.dirty[kind] = false;
  } catch (e) { ind.textContent = "save failed: " + e.message; }
}

// ---- approve / delete ------------------------------------------------------

async function approve() {
  const id = state.currentId;
  if (!id) return;
  // Flush pending edits — but ONLY for layers the user actually edited, so approving after
  // correcting just the Verbatim layer never fabricates an Editorial revision from stale prefill.
  clearTimeout(state.saveTimers.verbatim); clearTimeout(state.saveTimers.editorial);
  if (state.dirty.verbatim) await saveRevision("verbatim");
  if (state.dirty.editorial) await saveRevision("editorial");

  const layer = $("approve-layer").value;
  let text;
  if (layer === "raw") text = (state.currentDetail && state.currentDetail.raw_text) || "";
  else if (layer === "verbatim") text = $("verbatim-text").value;
  else text = $("editorial-text").value;

  if (!text.trim()) { toast("Nothing to send — the text is empty."); return; }
  try {
    const r = await api("/api/recordings/" + id + "/approve", {
      method: "POST",
      body: JSON.stringify({ text, source_layer: layer }),
    });
    toast(r.copied ? "Copied to clipboard ✓  (saved to " + r.file + ")" : "Saved to " + r.file + " (clipboard unavailable)");
    await refreshList();
    openRecording(id, true);
    loadCorrections(); // a verbatim correction may have just been learned
  } catch (e) { toast("Approve failed: " + e.message); }
}

async function deleteAudio() {
  const id = state.currentId;
  if (!id) return;
  try { await api("/api/recordings/" + id + "/audio", { method: "DELETE" }); toast("Audio deleted (transcript kept)."); refreshList(); }
  catch (e) { toast("Delete failed: " + e.message); }
}

async function deleteRecording() {
  const id = state.currentId;
  if (!id) return;
  if (!confirm("Delete this recording and all its transcripts?")) return;
  try {
    await api("/api/recordings/" + id, { method: "DELETE" });
    $("review-panel").classList.add("hidden");
    state.currentId = null; state.currentDetail = null;
    refreshList();
  } catch (e) { toast("Delete failed: " + e.message); }
}

// The wrong-language flag's action: the old transcript goes to history, what it taught the voice
// memory is withdrawn, and the recording is transcribed again in the language it sounded like.
async function retranscribeAs(code) {
  const id = state.currentId;
  if (!id) return;
  if (!confirm("Transcribe this recording again as " + langLabel(code) + "?\n\nThe current transcript and your edits to it are kept in its history folder, and what they taught the voice memory is withdrawn.")) return;
  // An edit still waiting for its autosave belongs to the transcript being replaced: save it now,
  // so it is archived and withdrawn with that transcript instead of landing on the new one.
  await flushPendingSaves();
  try {
    await api("/api/recordings/" + id + "/retranscribe", { method: "POST", body: JSON.stringify({ language: code }) });
    state.layerChosen = false; // a new transcript: "Send from" starts from its own default again
    toast("Re-transcribing as " + langLabel(code) + " …");
    await refreshList();
    openRecording(id, true);
  } catch (e) { toast("Re-transcribe failed: " + e.message); }
}

async function retryRec(id) {
  try { await api("/api/recordings/" + id + "/retry", { method: "POST" }); openRecording(id, true); refreshList(); }
  catch (e) { toast("Retry failed: " + e.message); }
}
window.retryRec = retryRec;
window.playSeg = playSeg;

// ---- personal memory -------------------------------------------------------

async function loadGlossary() {
  let terms;
  try { terms = await api("/api/glossary"); } catch (_) { return; }
  const ul = $("glossary-list");
  ul.innerHTML = "";
  terms.forEach((t) => {
    const li = document.createElement("li");
    const aliases = (t.aliases || []).length ? " (" + t.aliases.map(esc).join(", ") + ")" : "";
    li.innerHTML = "<span><b>" + esc(t.canonical) + "</b>" + aliases + "</span>";
    const rm = document.createElement("button");
    rm.className = "rm";
    rm.textContent = "✕";
    rm.title = "remove";
    rm.onclick = () => removeTerm(t.canonical);
    li.appendChild(rm);
    ul.appendChild(li);
  });
}

async function addTerm() {
  const canonical = $("gloss-canonical").value.trim();
  if (!canonical) return;
  const aliases = $("gloss-aliases").value.split(",").map((s) => s.trim()).filter(Boolean);
  try {
    await api("/api/glossary", { method: "POST", body: JSON.stringify({ canonical, aliases }) });
    $("gloss-canonical").value = "";
    $("gloss-aliases").value = "";
    loadGlossary();
  } catch (e) { toast("Add failed: " + e.message); }
}

async function removeTerm(canonical) {
  try {
    await api("/api/glossary/remove", { method: "POST", body: JSON.stringify({ canonical }) });
    loadGlossary();
  } catch (e) { toast("Remove failed: " + e.message); }
}

async function loadCorrections() {
  let corr;
  try { corr = await api("/api/corrections"); } catch (_) { return; }
  const ul = $("corrections-list");
  $("corrections-empty").classList.toggle("hidden", corr.length > 0);
  ul.innerHTML = "";
  corr.forEach((c) => {
    const li = document.createElement("li");
    li.innerHTML =
      '<span class="mono">' + esc(c.recognized) +
      ' <span class="arrow">→</span> ' + esc(c.corrected) +
      ' <span class="count">' + c.count + "×</span> " + langBadge(c.language) + "</span>";
    const rm = document.createElement("button");
    rm.className = "rm";
    rm.textContent = "✕";
    rm.title = "forget";
    rm.onclick = () => forgetCorrection(c.recognized, c.language);
    li.appendChild(rm);
    ul.appendChild(li);
  });
}

async function forgetCorrection(recognized, language) {
  try {
    await api("/api/corrections/forget", { method: "POST", body: JSON.stringify({ recognized, language }) });
    loadCorrections();
  } catch (e) { toast("Forget failed: " + e.message); }
}

async function loadMarkers() {
  try {
    state.markers = await api("/api/markers");
    $("markers-text").value = state.markers.join("\n");
  } catch (_) {}
}

async function saveMarkers() {
  const markers = $("markers-text").value.split("\n").map((s) => s.trim()).filter(Boolean);
  try {
    await api("/api/markers", { method: "PUT", body: JSON.stringify({ markers }) });
    state.markers = markers;
    $("markers-saved").textContent = "saved ✓";
    setTimeout(() => ($("markers-saved").textContent = ""), 2000);
    updateMarkerHint();
  } catch (e) { toast("Save failed: " + e.message); }
}

function loadMemory() {
  loadGlossary();
  loadCorrections();
  loadMarkers();
}

// ---- think-aloud structuring ------------------------------------------------

// Normalized contains-check, mirroring the server's word-core matching closely enough for a hint.
function normalizeForMarker(s) {
  return (" " + (s || "").toLowerCase().replace(/[.,!?;:"'()]/g, " ").replace(/\s+/g, " ").trim() + " ");
}

function textHasMarker(text) {
  const t = normalizeForMarker(text);
  return (state.markers || []).some((m) => {
    const n = normalizeForMarker(m);
    return n.trim() && t.includes(n);
  });
}

function updateMarkerHint() {
  const hint = $("marker-hint");
  const text = $("editorial-text").value;
  if (textHasMarker(text)) {
    hint.textContent = "marker detected — Structure will split context from request";
    hint.classList.add("found");
  } else {
    hint.textContent = "no marker phrase in this text";
    hint.classList.remove("found");
  }
}

// Replace the Editorial box with the structured context/request draft (explicit action; the user
// reviews and can still edit — nothing is reformatted invisibly at handoff).
async function structureEditorial() {
  const text = $("editorial-text").value;
  if (!text.trim()) { toast("Editorial text is empty."); return; }
  try {
    const r = await api("/api/structure", { method: "POST", body: JSON.stringify({ text }) });
    if (!r.found) { toast("No marker phrase found — say e.g. “so what I want you to do”."); return; }
    $("editorial-text").value = r.structured.draft;
    scheduleSave("editorial");
    toast("Structured at “" + r.structured.marker + "” — review the split, then approve.");
  } catch (e) { toast("Structure failed: " + e.message); }
}

// ---- ux: tabs, find/replace, keyboard --------------------------------------

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
  const pane = $("tab-" + name);
  if (pane) pane.classList.add("active");
  // Find/replace edits text, so it belongs to the two editor tabs only.
  $("find-bar").classList.toggle("hidden", !(name === "verbatim" || name === "editorial"));
  if (name === "editorial") updateMarkerHint();
}

function activeEditorKind() {
  const active = document.querySelector(".tab.active");
  const name = active ? active.dataset.tab : "raw";
  return name === "verbatim" || name === "editorial" ? name : null;
}

function updateFindCount() {
  const kind = activeEditorKind();
  const find = $("find-input").value;
  if (!kind || !find) { $("find-count").textContent = ""; return; }
  const c = $(kind + "-text").value.split(find).length - 1;
  $("find-count").textContent = c + " match" + (c === 1 ? "" : "es");
}

function replaceAll() {
  const kind = activeEditorKind();
  if (!kind) return;
  const find = $("find-input").value;
  if (!find) return;
  const ta = $(kind + "-text");
  const parts = ta.value.split(find);
  const count = parts.length - 1;
  if (count > 0) {
    ta.value = parts.join($("replace-input").value);
    scheduleSave(kind); // mark dirty + autosave (programmatic .value doesn't fire oninput)
  }
  $("find-count").textContent = count + " replaced";
}

// Apply a learned-correction suggestion: replace whole-word (core-matched) occurrences of the
// recognized word with the correction in the Verbatim editor. Never touches raw; you review the result.
function applySuggestion(recognized, replacement) {
  switchTab("verbatim");
  const ta = $("verbatim-text");
  // Pairs learned before a fix kept surrounding punctuation ("tokyo," → "Tokio,"): compare and
  // replace the bare words, and keep the text's own punctuation around them.
  const bare = (w) => (w || "").replace(/^[.,!?;:"'()]+|[.,!?;:"'()]+$/g, "");
  const key = bare(recognized).toLowerCase();
  const repl = bare(replacement);
  let applied = 0;
  ta.value = ta.value
    .split(/(\s+)/)
    .map((p) => {
      const m = p.match(/^([.,!?;:"'()]*)(.*?)([.,!?;:"'()]*)$/);
      if (m && m[2].toLowerCase() === key) { applied++; return m[1] + repl + m[3]; }
      return p;
    })
    .join("");
  if (applied) {
    scheduleSave("verbatim");
    toast("Applied " + applied + "× : " + recognized + " → " + replacement);
  } else {
    toast("'" + recognized + "' not found in the Verbatim text");
  }
}

function onKey(e) {
  const t = e.target;
  const typing = t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA");
  // Ctrl/Cmd+Enter approves even while typing in the editor.
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    if (!$("review-body").classList.contains("hidden")) { e.preventDefault(); approve(); }
    return;
  }
  if (typing) return;
  if (e.key === "r" || e.key === "R") { e.preventDefault(); state.recording ? stopRecording() : startRecording(); }
  else if ((e.key === "p" || e.key === "P") && state.recording) { e.preventDefault(); togglePause(); }
  else if (e.key === "l" || e.key === "L") { e.preventDefault(); cycleLanguage(); }
  else if ((e.key === "b" || e.key === "B") && state.script && !state.recording) { e.preventDefault(); scriptGoto(-1); }
  else if ((e.key === "s" || e.key === "S") && state.script && !state.recording) { e.preventDefault(); scriptGoto(+1); }
  else if (e.key === "Escape") {
    if (state.recording) cancelRecording();
    else { $("review-panel").classList.add("hidden"); state.currentId = null; state.currentDetail = null; }
  }
  else if (e.key === "1") switchTab("raw");
  else if (e.key === "2") switchTab("verbatim");
  else if (e.key === "3") switchTab("editorial");
  else if (e.key === "4") switchTab("models");
}

// ---- recording script (the voice-command bench) ------------------------------
// The backend (dictaphone-core `script`) decides which line is next, what the clip is called and
// where the take goes; the page renders its state and says which recording was the take.

async function loadScripts() {
  try {
    const files = await api("/api/script/files");
    const sel = $("script-select");
    sel.innerHTML = "";
    $("script-panel").classList.toggle("hidden", files.length === 0);
    files.forEach((f) => {
      const o = document.createElement("option");
      o.value = f.name;
      o.textContent = f.name + " — " + f.lines + " lines, saved to " + f.corpus;
      sel.appendChild(o);
    });
    renderScript((await api("/api/script")).script);
  } catch (e) { toast("Could not list the recording scripts: " + e.message); }
}

async function openScript() {
  const name = $("script-select").value;
  if (!name) return;
  try {
    const r = await api("/api/script/open", { method: "POST", body: JSON.stringify({ name }) });
    renderScript(r.script);
    if (r.script && r.script.language) setLanguage(r.script.language, true);
    $("script-panel").open = true;
  } catch (e) { toast("Could not open the script: " + e.message); }
}

async function closeScript() {
  try { await api("/api/script/close", { method: "POST" }); } catch (_) {}
  renderScript(null);
}

async function scriptGoto(delta) {
  if (!state.script || state.recording) return;
  const index = Math.max(0, Math.min(state.script.total, state.script.index + delta));
  try {
    const r = await api("/api/script/goto", { method: "POST", body: JSON.stringify({ index }) });
    renderScript(r.script);
  } catch (e) { toast(e.message); }
}

function renderScript(s) {
  state.script = s;
  const on = !!s;
  $("script-body").classList.toggle("hidden", !on);
  $("script-close-btn").classList.toggle("hidden", !on);
  $("script-open-btn").classList.toggle("hidden", on);
  $("script-select").disabled = on;
  $("script-hint").classList.toggle("hidden", !on);
  if (!on) { $("script-last").textContent = ""; return; }
  if (s.current) {
    $("script-progress").textContent =
      "Line " + (s.index + 1) + " of " + s.total + " · " + s.saved + " saved · into " + s.corpus;
    $("script-guidance").textContent = s.current.guidance;
    $("script-text").value = s.current.text;
    $("script-text").disabled = false;
    $("script-original").textContent = s.current.text !== s.current.original
      ? "Your wording — the script said: “" + s.current.original + "”" : "";
    $("script-hint").textContent =
      "Script: your next recording is saved as " + s.current.clip +
      ". R = record / stop, B = redo previous, S = skip. Change the words in the box first if you say it differently.";
  } else {
    $("script-progress").textContent = "All " + s.total + " lines passed · " + s.saved + " saved in " + s.corpus;
    $("script-guidance").textContent = "";
    $("script-text").value = "✓ Done";
    $("script-text").disabled = true;
    $("script-original").textContent = "";
    $("script-hint").textContent = "Script done: B redoes the last line; Close script to record normally again.";
  }
  $("script-back-btn").disabled = s.index === 0;
  $("script-skip-btn").disabled = !s.current;
}

async function takeScriptLine(id) {
  try {
    // The words in the box are what was said: the owner may have changed them to his own wording.
    const text = $("script-text").value;
    const r = await api("/api/script/take", { method: "POST", body: JSON.stringify({ recording_id: id, text }) });
    renderScript(r.script);
    const take = r.script && r.script.last;
    if (take) {
      showTake(take, null);
      pollTake(id, take);
    }
  } catch (e) { toast("The take was not saved: " + e.message); }
}

function showTake(take, heard) {
  $("script-last").textContent = take.clip + " saved (“" + take.text + "”)" +
    (heard === null ? " · transcribing…" : " · heard: “" + heard + "”");
}

// What the model heard for the last take, once it is transcribed: the quick check that the take is
// usable (B redoes it). Stops when a newer take replaces it, or after ~30 s.
async function pollTake(id, take) {
  for (let i = 0; i < 60; i++) {
    await new Promise((res) => setTimeout(res, 500));
    if (!state.script || !state.script.last || state.script.last.recording_id !== id) return;
    try {
      const d = await api("/api/recordings/" + id);
      if (d.raw_text != null) { showTake(take, d.raw_text.trim()); return; }
      if (d.meta && d.meta.state === "failed") { showTake(take, "(transcription failed)"); return; }
    } catch (_) {}
  }
}

// ---- wiring ----------------------------------------------------------------

function init() {
  $("record-btn").onclick = () => (state.recording ? stopRecording() : startRecording());
  document.querySelectorAll("#lang-toggle button").forEach((b) => {
    b.onclick = () => setLanguage(b.dataset.lang, true);
  });
  setLanguage(savedLanguage() || "en");
  $("approve-layer").addEventListener("change", () => { state.layerChosen = true; });
  $("pause-btn").onclick = togglePause;
  $("cancel-btn").onclick = cancelRecording;
  $("import-file").addEventListener("change", (e) => { importFile(e.target.files[0]); e.target.value = ""; });
  $("replace-all-btn").onclick = replaceAll;
  $("find-input").addEventListener("input", updateFindCount);
  document.addEventListener("keydown", onKey);
  $("close-review").onclick = () => { $("review-panel").classList.add("hidden"); state.currentId = null; state.currentDetail = null; };
  $("approve-btn").onclick = approve;
  $("delete-audio-btn").onclick = deleteAudio;
  $("delete-btn").onclick = deleteRecording;
  $("verbatim-text").oninput = () => scheduleSave("verbatim");
  $("editorial-text").oninput = () => { scheduleSave("editorial"); updateMarkerHint(); };
  $("structure-btn").onclick = structureEditorial;
  $("compare-btn").onclick = compareModels;
  $("markers-save-btn").onclick = saveMarkers;
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.onclick = () => switchTab(tab.dataset.tab);
  });

  $("gloss-add-btn").onclick = addTerm;
  $("gloss-canonical").addEventListener("keydown", (e) => { if (e.key === "Enter") addTerm(); });
  $("gloss-aliases").addEventListener("keydown", (e) => { if (e.key === "Enter") addTerm(); });
  $("memory-panel").addEventListener("toggle", () => { if ($("memory-panel").open) loadMemory(); });
  $("engines-panel").addEventListener("toggle", () => { if ($("engines-panel").open) refreshEngines(); });
  // While the engines panel is open, keep its states fresh (a model loading takes a while).
  setInterval(() => { if ($("engines-panel").open) refreshEngines(); }, 3000);

  $("script-open-btn").onclick = openScript;
  $("script-close-btn").onclick = closeScript;
  $("script-back-btn").onclick = () => scriptGoto(-1);
  $("script-skip-btn").onclick = () => scriptGoto(+1);
  // In the words box: Enter keeps the wording (and gives R, B and S back), Esc undoes the edit.
  $("script-text").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); e.target.blur(); }
    else if (e.key === "Escape") {
      e.preventDefault();
      if (state.script && state.script.current) e.target.value = state.script.current.text;
      e.target.blur();
    }
  });

  loadStatus();
  loadDevices();
  loadScripts();
  refreshList();
  loadMemory();
  setInterval(refreshList, 1500);
}

init();
