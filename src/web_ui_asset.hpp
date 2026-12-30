// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

namespace xe2 {

// Built-in single-file chat Web UI served by `xe-serve serve` at GET / and GET /ui.
// No external requests, fonts, scripts, or build step: works offline on loopback.
inline constexpr const char* kServeChatHtml = R"XE_UI(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>xe-serve chat</title>
<style>
:root{
  --bg:#0b0f14; --panel:#111821; --panel-2:#16202b; --line:#243242;
  --text:#e6edf5; --muted:#8ea1b5; --accent:#38bdf8; --accent-2:#0ea5e9;
  --user:#16324a; --assistant:#141d27; --danger:#f87171; --ok:#34d399;
  --radius:12px; --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --sans:system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
}
@media (prefers-color-scheme:light){
  :root{--bg:#f4f7fb;--panel:#ffffff;--panel-2:#eef3f8;--line:#d6e0ea;--text:#10202e;
        --muted:#5b6c7d;--user:#dff1ff;--assistant:#ffffff;}
}
*{box-sizing:border-box}
html,body{height:100%;margin:0;background:var(--bg);color:var(--text);font-family:var(--sans);font-size:15px}
body{display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--panel)}
.brand{font-weight:700;letter-spacing:.2px;display:flex;align-items:center;gap:8px}
.dot{width:10px;height:10px;border-radius:50%;background:var(--ok);box-shadow:0 0 0 3px rgba(52,211,153,.15)}
header .spacer{flex:1}
.pill{font:12px/1.4 var(--mono);color:var(--muted);background:var(--panel-2);border:1px solid var(--line);border-radius:999px;padding:4px 10px;max-width:52vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;display:inline-flex;align-items:center;gap:6px}
.pill select{background:transparent;border:0;color:var(--text);font:inherit;padding:0 2px;cursor:pointer;max-width:42vw}
.pill select option{background:var(--panel);color:var(--text)}
button,select,input,textarea{font:inherit;color:inherit}
button{cursor:pointer;border:1px solid var(--line);background:var(--panel-2);border-radius:8px;padding:7px 12px;transition:background .12s,border-color .12s}
button:hover{border-color:var(--accent)}
button:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button.primary{background:var(--accent-2);border-color:var(--accent-2);color:#00131f;font-weight:650}
button.primary:disabled{opacity:.5;cursor:not-allowed}
button.danger{border-color:var(--danger);color:var(--danger)}
main{flex:1;min-height:0;display:flex;flex-direction:column}
#log{flex:1;min-height:0;overflow-y:auto;padding:18px 16px;display:flex;flex-direction:column;gap:14px}
.wrap{width:min(980px,100%);margin:0 auto}
.msg{display:flex;gap:10px;align-items:flex-start}
.msg .role{flex:0 0 auto;font:11px/1.4 var(--mono);color:var(--muted);border:1px solid var(--line);border-radius:6px;padding:2px 6px;margin-top:2px;text-transform:uppercase}
.bubble{flex:1;min-width:0;background:var(--assistant);border:1px solid var(--line);border-radius:var(--radius);padding:10px 13px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55}
.msg.user .bubble{background:var(--user)}
.thinking{color:var(--muted);font-style:italic;font-size:13.5px;margin-bottom:6px;padding-left:10px;border-left:2px solid var(--line);white-space:pre-wrap}
.empty{color:var(--muted);text-align:center;padding:36px 16px}
.empty h1{font-size:20px;color:var(--text);margin:0 0 8px}
.suggestions{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-top:14px}
.suggestions button{font-size:13px}
form.composer{border-top:1px solid var(--line);background:var(--panel);padding:12px 16px 16px}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px;font-size:12.5px;color:var(--muted)}
.controls label{display:flex;align-items:center;gap:5px}
.controls input[type=number],.controls select{width:78px;background:var(--panel-2);border:1px solid var(--line);border-radius:7px;padding:4px 6px}
.controls select{width:auto}
.inputrow{display:flex;gap:10px;align-items:flex-end}
#prompt{flex:1;resize:none;min-height:48px;max-height:220px;background:var(--panel-2);border:1px solid var(--line);border-radius:var(--radius);padding:11px 12px;line-height:1.45}
#status{font-size:12px;color:var(--muted);min-height:18px;margin-top:6px;display:flex;gap:14px;flex-wrap:wrap;align-items:center}
#status .err{color:var(--danger)}
.prog{display:inline-flex;align-items:center;gap:8px;flex:1;min-width:180px}
.prog-track{flex:0 1 160px;height:6px;border-radius:999px;background:var(--panel-2);border:1px solid var(--line);overflow:hidden}
.prog-fill{height:100%;width:0;background:var(--accent);transition:width .12s linear}
.banner{background:#3b1111;border:1px solid var(--danger);border-radius:8px;padding:8px 12px;margin:10px 16px;display:none}
.banner.show{display:block}
@media (max-width:640px){.pill{max-width:58vw} header{padding:8px 10px} #log{padding:12px 10px} .prog{flex-direction:column;align-items:stretch;gap:4px} .prog-track{flex:none;width:100%}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot" aria-hidden="true"></span>xe-serve</div>
  <span class="pill" id="modelPill" title="Active model">model: loading...</span>
  <span class="spacer"></span>
  <button type="button" id="newChat" title="Clear conversation">New chat</button>
</header>
<div class="banner" id="keyBanner">
  This server requires an API key. Enter it below; it is kept only in this browser tab.
  <span style="display:inline-flex;gap:6px;margin-left:8px">
    <input id="keyInput" type="password" autocomplete="off" placeholder="API key" style="width:220px;background:var(--panel-2);border:1px solid var(--line);border-radius:7px;padding:4px 8px">
    <button type="button" id="saveKey">Use key</button>
  </span>
</div>
<main>
  <div id="log" role="log" aria-live="polite">
    <div class="wrap" id="empty">
      <div class="empty">
        <h1>Chat with your local xe-serve model</h1>
        <div>Local model, local hardware. This page talks only to this server.</div>
        <div class="suggestions">
          <button type="button" data-prompt="Explain how a heat pump works and how COP changes with outdoor temperature.">Explain heat pumps</button>
          <button type="button" data-prompt="Write a thread-safe Python LRU cache with per-entry TTL and pytest tests.">Write a Python module</button>
          <button type="button" data-prompt="Summarize the tradeoffs of BF16, INT8, and asymmetric INT4 KV cache quantization for long-context inference.">Compare KV cache formats</button>
        </div>
      </div>
    </div>
  </div>
  <form class="composer" id="composer">
    <div class="controls">
      <label>Temperature <input id="temperature" type="number" min="0" max="2" step="0.05" value="1.0"></label>
      <label>Top-p <input id="topP" type="number" min="0.05" max="1" step="0.01" value="0.95"></label>
      <label>Top-k <input id="topK" type="number" min="0" max="2048" step="1" value="20" title="Model-card defaults: 20 (Qwen4/Qwen3), 64 (Muse Glimmer); 0 = server default"></label>
      <label>Max tokens <input id="maxTokens" type="number" min="1" max="32768" step="1" value="1024"></label>
      <label>Thinking
        <select id="thinking">
          <option value="default" selected>model default</option>
          <option value="on">on</option>
          <option value="off">off</option>
        </select>
      </label>
    </div>
    <div class="controls" style="margin-top:-4px">
      <span title="Real model-card sampling defaults; adjust per model family">Model-card defaults: T=1.0 · top_p=0.95 · top_k=20 (Muse Glimmer 64)</span>
    </div>
    <div class="inputrow">
      <textarea id="prompt" rows="2" placeholder="Type a message. Enter sends, Shift+Enter adds a line." aria-label="Message"></textarea>
      <button type="button" id="stop" class="danger" disabled title="Stop generating">Stop</button>
      <button type="submit" id="send" class="primary">Send</button>
    </div>
    <div id="status" role="status"></div>
  </form>
</main>
<script>
(function(){
  const $ = id => document.getElementById(id);
  const log = $("log"), form = $("composer"), promptEl = $("prompt");
  const sendBtn = $("send"), stopBtn = $("stop"), statusEl = $("status");
  let messages = [], controller = null, modelId = "", models = [], apiKey = "";

  try { apiKey = sessionStorage.getItem("xe_api_key") || ""; } catch (_) {}
  apiKey = apiKey || localStorage.getItem("xe_api_key") || "";

  function setStatus(text, err) {
    statusEl.innerHTML = "";
    const span = document.createElement("span");
    if (err) span.className = "err";
    span.textContent = text || "";
    statusEl.appendChild(span);
  }

  function setPromptProgress(pp) {
    const total = Math.max(0, Number(pp.total) || 0);
    const cache = Math.max(0, Number(pp.cache) || 0);
    const processed = Math.max(0, Number(pp.processed) || 0);
    const timeMs = Math.max(0, Number(pp.time_ms) || 0);
    const pct = total > 0 ? Math.min(100, Math.round((processed / total) * 100)) : 0;
    const uncached = Math.max(0, processed - cache);
    const rate = timeMs > 0 && uncached > 0 ? " · " + Math.round((uncached * 1000) / timeMs).toLocaleString() + " tok/s" : "";
    const cachedTxt = cache > 0 ? " (" + cache.toLocaleString() + " cached)" : "";
    statusEl.innerHTML = "";
    const wrap = document.createElement("div"); wrap.className = "prog";
    const track = document.createElement("div"); track.className = "prog-track";
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", String(pct));
    const fill = document.createElement("div"); fill.className = "prog-fill";
    fill.style.width = pct + "%";
    track.appendChild(fill);
    const label = document.createElement("span");
    label.textContent = "Processing prompt " + pct + "% · " + processed.toLocaleString() + " / " + total.toLocaleString() + " tok" + cachedTxt + rate;
    wrap.appendChild(track); wrap.appendChild(label);
    statusEl.appendChild(wrap);
  }

  function renderModelPill() {
    const pill = $("modelPill");
    pill.innerHTML = "";
    if (models.length > 1) {
      const lbl = document.createElement("span");
      lbl.textContent = "model:";
      const sel = document.createElement("select");
      sel.id = "modelSelect";
      sel.setAttribute("aria-label", "Select model");
      models.forEach(item => {
        const opt = document.createElement("option");
        opt.value = item.id;
        opt.textContent = item.id;
        if (item.id === modelId) opt.selected = true;
        sel.appendChild(opt);
      });
      sel.addEventListener("change", () => {
        modelId = sel.value;
        setStatus("Selected model: " + modelId);
      });
      pill.appendChild(lbl);
      pill.appendChild(sel);
      pill.title = models.length + " models available";
      return;
    }
    const item = models[0];
    pill.textContent = "model: " + (modelId || "unknown");
    if (item && item.meta && item.meta.n_ctx) pill.title = "Context: " + Number(item.meta.n_ctx).toLocaleString() + " tokens";
  }

  async function loadModel() {
    try {
      const headers = {};
      if (apiKey) headers["Authorization"] = "Bearer " + apiKey;
      const res = await fetch("/v1/models", { headers });
      if (res.status === 401) { showKeyBanner(); return; }
      const obj = await res.json();
      models = obj && Array.isArray(obj.data) ? obj.data.filter(m => m && m.id) : [];
      if (!models.some(m => m.id === modelId)) modelId = models[0] ? models[0].id : "";
      renderModelPill();
    } catch (e) {
      $("modelPill").textContent = "model: offline";
    }
  }
  function showKeyBanner() { $("keyBanner").classList.add("show"); }

  function scrollBottom() { log.scrollTop = log.scrollHeight; }
  function addMessage(role, text, label) {
    const wrap = document.createElement("div"); wrap.className = "wrap";
    const msg = document.createElement("div"); msg.className = "msg " + role;
    const roleEl = document.createElement("div"); roleEl.className = "role";
    roleEl.textContent = label || (role === "user" ? "You" : "Model");
    const bubble = document.createElement("div"); bubble.className = "bubble";
    const thinking = document.createElement("div"); thinking.className = "thinking"; thinking.style.display = "none";
    const body = document.createElement("div"); body.textContent = text || "";
    bubble.appendChild(thinking); bubble.appendChild(body);
    msg.appendChild(roleEl); msg.appendChild(bubble);
    wrap.appendChild(msg); log.appendChild(wrap);
    scrollBottom();
    return { thinking, body, wrap };
  }

  function clearEmpty() { const e = $("empty"); if (e) e.remove(); }
  function resetLog() { log.innerHTML = '<div class="wrap" id="empty"><div class="empty"><h1>Chat with your local xe-serve model</h1><div>Local model, local hardware. This page talks only to this server.</div></div></div>'; bindSuggestions(); }

  async function send(text) {
    if (!text.trim() || controller) return;
    clearEmpty();
    const activeModel = modelId;
    messages.push({ role: "user", content: text });
    addMessage("user", text);
    const view = addMessage("assistant", "", models.length > 1 && activeModel ? "Model · " + activeModel : "Model");
    promptEl.value = ""; autoGrow();
    sendBtn.disabled = true; stopBtn.disabled = false;
    controller = new AbortController();
    const started = performance.now();
    setStatus("Waiting for " + (activeModel || "model") + "…");
    let firstTokenMs = null, reasoningText = "", contentText = "", tokens = 0, streamChars = 0;
    function liveStatus() {
      const elapsed = (performance.now() - started) / 1000;
      const est = Math.max(1, Math.round(streamChars / 4));
      const rate = elapsed > 0 ? est / elapsed : 0;
      setStatus("streaming… " + (firstTokenMs !== null ? "first token " + Math.round(firstTokenMs) + " ms · " : "") +
                "~" + rate.toFixed(1) + " tok/s (live)");
    }

    const payload = {
      model: activeModel || undefined,
      messages: messages.slice(),
      max_tokens: Math.max(1, Number($("maxTokens").value) || 1024),
      stream: true,
      return_progress: true,
      stream_options: { include_usage: true }
    };
    const temp = Number($("temperature").value);
    if (temp <= 0) payload.temperature = 0.0;
    else {
      payload.temperature = temp;
      payload.top_p = Math.max(0.05, Math.min(1, Number($("topP").value) || 0.95));
      const topK = Math.max(0, Math.floor(Number($("topK").value) || 0));
      if (topK > 0) payload.top_k = topK;
    }
    const think = $("thinking").value;
    if (think === "on" || think === "off") payload.chat_template_kwargs = { enable_thinking: think === "on" };

    try {
      const headers = { "Content-Type": "application/json", "Accept": "text/event-stream" };
      if (apiKey) headers["Authorization"] = "Bearer " + apiKey;
      const res = await fetch("/v1/chat/completions", {
        method: "POST", headers, body: JSON.stringify(payload), signal: controller.signal
      });
      if (res.status === 401) { showKeyBanner(); throw new Error("API key required (enter it above)"); }
      if (!res.ok) {
        const detail = await res.text();
        throw new Error("HTTP " + res.status + ": " + detail.slice(0, 300));
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, idx).trim(); buf = buf.slice(idx + 1);
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") continue;
          let obj; try { obj = JSON.parse(data); } catch (_) { continue; }
          if (obj.error) throw new Error(obj.error.message || JSON.stringify(obj.error));
          if (obj.prompt_progress && firstTokenMs === null) setPromptProgress(obj.prompt_progress);
          if (obj.usage && obj.usage.completion_tokens) tokens = obj.usage.completion_tokens;
          const choice = obj.choices && obj.choices[0];
          if (!choice) continue;
          const delta = choice.delta || {};
          if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
            if (firstTokenMs === null) firstTokenMs = performance.now() - started;
            reasoningText += delta.reasoning_content;
            streamChars += delta.reasoning_content.length;
            view.thinking.style.display = "block";
            view.thinking.textContent = reasoningText;
          }
          if (typeof delta.content === "string" && delta.content) {
            if (firstTokenMs === null) firstTokenMs = performance.now() - started;
            contentText += delta.content;
            streamChars += delta.content.length;
            view.body.textContent = contentText;
          }
          if (streamChars > 0) liveStatus();
          scrollBottom();
        }
      }
      if (!contentText && reasoningText) view.body.textContent = "";
      messages.push({ role: "assistant", content: contentText || reasoningText });
      const elapsed = (performance.now() - started) / 1000;
      const rate = elapsed > 0 ? (tokens || Math.max(1, contentText.length / 4)) / elapsed : 0;
      setStatus((tokens ? tokens + " tok · " : "") + rate.toFixed(1) + " tok/s" +
        (firstTokenMs !== null ? " · first token " + Math.round(firstTokenMs) + " ms" : ""));
    } catch (e) {
      if (e.name === "AbortError") setStatus("Stopped");
      else setStatus(e.message || String(e), true);
      if (!contentText && !reasoningText) view.wrap.remove();
    } finally {
      controller = null; sendBtn.disabled = false; stopBtn.disabled = true;
      promptEl.focus(); scrollBottom();
    }
  }

  function autoGrow() { promptEl.style.height = "auto"; promptEl.style.height = Math.min(promptEl.scrollHeight, 220) + "px"; }
  function bindSuggestions() {
    document.querySelectorAll("[data-prompt]").forEach(btn => {
      btn.addEventListener("click", () => { promptEl.value = btn.getAttribute("data-prompt"); autoGrow(); promptEl.focus(); });
    });
  }
  form.addEventListener("submit", e => { e.preventDefault(); send(promptEl.value); });
  promptEl.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(promptEl.value); }
  });
  promptEl.addEventListener("input", autoGrow);
  stopBtn.addEventListener("click", () => { if (controller) controller.abort(); });
  $("newChat").addEventListener("click", () => { if (controller) controller.abort(); messages = []; setStatus(""); resetLog(); });
  $("saveKey").addEventListener("click", () => {
    apiKey = $("keyInput").value.trim();
    try { localStorage.setItem("xe_api_key", apiKey); } catch (_) {}
    $("keyBanner").classList.remove("show");
    loadModel();
  });
  bindSuggestions();
  loadModel();
})();
</script>
</body>
</html>
)XE_UI";

} // namespace xe2
