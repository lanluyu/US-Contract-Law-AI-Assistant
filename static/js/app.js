/* ── State ─────────────────────────────────────────────────────────────────── */
const STATE = {
  threadId: "",
  streaming: false,
  sessions: [],
  // Token counters (reset on new chat, accumulate across turns)
  sessionTotalTokens: 0,
};

const STORAGE_KEY = "law_sessions";
const MAX_SESSIONS = 30;

/* ── DOM refs ──────────────────────────────────────────────────────────────── */
const $ = id => document.getElementById(id);
const messages      = $("messages");
const welcome       = $("welcome");
const userInput     = $("userInput");
const sendBtn       = $("sendBtn");
const charCount     = $("charCount");
const newChatBtn    = $("newChatBtn");
const sessionList   = $("sessionList");
const sidebarToggle = $("sidebarToggle");
const sidebar       = document.querySelector(".sidebar");
const tokenUsage    = $("tokenUsage");

/* ── Marked config ─────────────────────────────────────────────────────────── */
marked.setOptions({ breaks: true, gfm: true });

const renderer = new marked.Renderer();
renderer.code = (code, lang) => {
  const hl = (lang && hljs.getLanguage(lang))
    ? hljs.highlight(code, { language: lang }).value
    : hljs.highlightAuto(code).value;
  return `<pre><code class="hljs language-${lang || ''}">${hl}</code></pre>`;
};
marked.use({ renderer });

/* ── Startup ───────────────────────────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", () => {
  loadSessions();
  renderSessionList();
  setupInputEvents();
  setupButtons();
});

/* ── Session persistence ───────────────────────────────────────────────────── */
function loadSessions() {
  try { STATE.sessions = JSON.parse(localStorage.getItem(STORAGE_KEY)) || []; }
  catch { STATE.sessions = []; }
}

function saveSessions() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(STATE.sessions.slice(0, MAX_SESSIONS)));
}

function upsertSession(id, title) {
  const existing = STATE.sessions.find(s => s.id === id);
  if (existing) { existing.title = title; existing.ts = Date.now(); }
  else { STATE.sessions.unshift({ id, title, ts: Date.now() }); }
  saveSessions();
  renderSessionList();
}

function renderSessionList() {
  sessionList.innerHTML = "";
  if (STATE.sessions.length === 0) {
    sessionList.innerHTML = '<div style="padding:12px 10px;font-size:13px;color:var(--text-muted)">暂无历史对话</div>';
    return;
  }
  STATE.sessions.forEach(s => {
    const el = document.createElement("div");
    el.className = "session-item" + (s.id === STATE.threadId ? " active" : "");
    el.innerHTML = `<span class="session-item-icon">💬</span>
                    <span class="session-item-text">${escapeHtml(s.title)}</span>`;
    el.addEventListener("click", () => switchSession(s.id));
    sessionList.appendChild(el);
  });
}

function switchSession(id) {
  STATE.threadId = id;
  STATE.sessionTotalTokens = 0;
  tokenUsage.classList.remove("visible");
  renderSessionList();
  messages.innerHTML = "";

  const session = STATE.sessions.find(s => s.id === id);
  if (session && session.messages && session.messages.length > 0) {
    hideWelcome();
    session.messages.forEach(m => {
      if (m.role === "user") appendUserMsg(m.content);
      else if (m.role === "ai") appendAiMsgStatic(m.content);
    });
  } else {
    appendSystemMsg("已切换到历史会话，继续提问即可");
  }
}

/* ── Input events ──────────────────────────────────────────────────────────── */
function setupInputEvents() {
  userInput.addEventListener("input", () => {
    const len = userInput.value.length;
    charCount.textContent = `${len} / 12000`;
    sendBtn.disabled = len === 0 || STATE.streaming;
    autoResize(userInput);
  });

  userInput.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!sendBtn.disabled) sendMessage();
    }
  });
}

function autoResize(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 180) + "px";
}

/* ── Buttons ───────────────────────────────────────────────────────────────── */
function setupButtons() {
  newChatBtn.addEventListener("click", startNewChat);
  sendBtn.addEventListener("click", sendMessage);
  sidebarToggle.addEventListener("click", toggleSidebar);

  document.querySelectorAll(".example-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      userInput.value = btn.dataset.q;
      userInput.dispatchEvent(new Event("input"));
      sendMessage();
    });
  });
}

function startNewChat() {
  STATE.threadId = "";
  STATE.sessionTotalTokens = 0;
  messages.innerHTML = "";
  welcome.style.display = "";
  userInput.value = "";
  userInput.style.height = "auto";
  charCount.textContent = "0 / 12000";
  sendBtn.disabled = true;
  tokenUsage.classList.remove("visible");
  renderSessionList();
}

function toggleSidebar() {
  if (window.innerWidth <= 640) {
    sidebar.classList.toggle("mobile-open");
  } else {
    sidebar.classList.toggle("collapsed");
  }
}

/* ── Token display ─────────────────────────────────────────────────────────── */
function updateTokenDisplay(usageData) {
  // usageData: { this_turn, session_total }
  const thisTurn = usageData.this_turn || 0;
  STATE.sessionTotalTokens = usageData.session_total || STATE.sessionTotalTokens;

  tokenUsage.textContent =
    `本次: ${thisTurn.toLocaleString()} tokens · 累计: ${STATE.sessionTotalTokens.toLocaleString()} tokens`;
  tokenUsage.classList.add("visible");
}

/* ── Send message ──────────────────────────────────────────────────────────── */
async function sendMessage() {
  const text = userInput.value.trim();
  if (!text || STATE.streaming) return;

  hideWelcome();
  appendUserMsg(text);

  userInput.value = "";
  userInput.style.height = "auto";
  charCount.textContent = "0 / 12000";
  sendBtn.disabled = true;
  STATE.streaming = true;

  const aiRow = appendAiMsg();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, thread_id: STATE.threadId }),
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let rawBuf = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      rawBuf += decoder.decode(value, { stream: true });
      const lines = rawBuf.split("\n");
      rawBuf = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = line.slice(6).trim();
        if (payload === "[DONE]") break;

        try {
          const data = JSON.parse(payload);

          if (data.type === "meta") {
            STATE.threadId = data.thread_id;

          } else if (data.type === "token" && data.token) {
            buffer += data.token;
            renderAiContent(aiRow, buffer);

          } else if (data.type === "usage") {
            updateTokenDisplay(data);
          }
        } catch { /* skip malformed frames */ }
      }
    }

    // Save to session history (title + messages)
    if (STATE.threadId) {
      const title = text.length > 28 ? text.slice(0, 28) + "…" : text;
      upsertSession(STATE.threadId, title);
      const session = STATE.sessions.find(s => s.id === STATE.threadId);
      if (session) {
        if (!session.messages) session.messages = [];
        session.messages.push({ role: "user", content: text });
        session.messages.push({ role: "ai", content: buffer });
        saveSessions();
      }
    }

    // Remove streaming cursor
    const cursor = aiRow.querySelector(".cursor");
    if (cursor) cursor.remove();

  } catch (err) {
    renderAiContent(aiRow, `**[连接错误]** ${err.message}，请刷新页面后重试。`);
    console.error(err);
  } finally {
    STATE.streaming = false;
    sendBtn.disabled = userInput.value.length === 0;
    scrollBottom();
  }
}

/* ── DOM helpers ───────────────────────────────────────────────────────────── */
function hideWelcome() {
  if (welcome) welcome.style.display = "none";
}

function appendUserMsg(text) {
  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `<div class="msg-bubble-user">${escapeHtml(text)}</div>`;
  messages.appendChild(row);
  scrollBottom();
}

function appendAiMsgStatic(markdown) {
  const row = document.createElement("div");
  row.className = "msg-row ai";
  row.innerHTML = `
    <div class="ai-label">
      <div class="ai-label-icon">⚖</div>
      美国法律助手
    </div>
    <div class="msg-content-ai">${marked.parse(markdown)}</div>`;
  messages.appendChild(row);
}

function appendAiMsg() {
  const row = document.createElement("div");
  row.className = "msg-row ai";
  row.innerHTML = `
    <div class="ai-label">
      <div class="ai-label-icon">⚖</div>
      美国法律助手
    </div>
    <div class="msg-content-ai"><span class="loading-hint" style="color:#9b9b9b;font-size:13px">正在分析问题...</span><span class="cursor"></span></div>`;
  messages.appendChild(row);
  scrollBottom();
  return row;
}

function renderAiContent(row, markdown) {
  const el = row.querySelector(".msg-content-ai");
  el.innerHTML = marked.parse(markdown) + '<span class="cursor"></span>';
  scrollBottom();
}

function appendSystemMsg(text) {
  const el = document.createElement("div");
  el.style.cssText = "text-align:center;font-size:13px;color:var(--text-muted);padding:16px 0";
  el.textContent = text;
  messages.appendChild(el);
}

function scrollBottom() { messages.scrollTop = messages.scrollHeight; }

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
