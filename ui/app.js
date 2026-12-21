(() => {
  'use strict';
  const IS_MINI = new URLSearchParams(location.search).get('mini') === '1';

  const state = {
    themePref: localStorage.getItem('kiln_theme_pref') || 'system',
    status: null,
    local: { models: [], adapters: [], profiles: [] },
    datasets: [],
    knowledge: [],
    activeKnowledge: [],
    threads: [],
    activeThreadId: null,
    messages: [],
    tree: null,
    jobs: [],
    trainJobs: [],
    hfItems: [],
    hfCategory: 'all',
    activeModelId: '',
    activeLora: '',
    graphMemoryOn: true,
    graphOverview: null,
    chatAttachments: [],
    canvasCode: '',
    isStreaming: false,
    streamAbort: null,
  };

  /* ── Theme & Desktop IPC ─────────────────────────────────────────────── */
  function resolveTheme(pref) {
    if (pref === 'light' || pref === 'dark') return pref;
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }
  function applyTheme(pref, persist = true) {
    state.themePref = pref;
    if (persist) localStorage.setItem('kiln_theme_pref', pref);
    const resolved = resolveTheme(pref);
    document.documentElement.setAttribute('data-theme', resolved);
    window.ipc?.postMessage('theme:' + resolved);
    document.querySelectorAll('#themeSegBar .seg-btn').forEach(b => b.classList.toggle('active', b.dataset.themePref === pref));
    const qUse = document.querySelector('#themeQuickIcon use');
    if (qUse) qUse.setAttribute('href', resolved === 'dark' ? '#i-sun' : '#i-moon');
    if (state.graphOverview) renderGraphCanvas();
  }
  if (window.__KILN_DESKTOP__) document.documentElement.classList.add('mica-active');
  window.matchMedia?.('(prefers-color-scheme: dark)').addEventListener('change', () => {
    if (state.themePref === 'system') applyTheme('system', false);
  });
  applyTheme(state.themePref, false);

  /* ── Helpers ─────────────────────────────────────────────────────────── */
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmtBytes = b => {
    const n = Number(b || 0);
    if (n < 1024) return n + ' B';
    if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
    return (n / 1048576).toFixed(2) + ' MB';
  };
  const cssVar = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function authHeaders(extra = {}) {
    const h = { ...extra };
    if (window.__KILN_TOKEN__ && !h['Authorization']) h['Authorization'] = 'Bearer ' + window.__KILN_TOKEN__;
    return h;
  }
  async function api(url, opts = {}) {
    const r = await fetch(url, { ...opts, headers: authHeaders(opts.headers || {}) });
    const txt = await r.text();
    let data = null;
    try { data = txt ? JSON.parse(txt) : null; } catch { data = txt; }
    if (!r.ok) throw new Error(data?.error || (typeof data === 'string' ? data : '') || ('HTTP ' + r.status));
    return data;
  }
  function toast(msg, kind = 'info') {
    const el = document.createElement('div');
    el.className = 'toast ' + kind;
    el.textContent = msg;
    document.getElementById('toastStack').appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }
  function openModal(id) { document.getElementById(id)?.classList.add('open'); }
  function closeModal(id) { document.getElementById(id)?.classList.remove('open'); }

  /* ── 5-Second Opening Animation ──────────────────────────────────────── */
  function startOpeningSplash(forceReplay = false) {
    if (IS_MINI) return;
    const enabled = localStorage.getItem('kiln_splash_enabled') !== 'false';
    const chk = document.getElementById('splashEnabledChk');
    if (chk) chk.checked = enabled;
    if (!forceReplay && !enabled) return;

    const overlay = document.getElementById('splashOverlay');
    if (!overlay || typeof window.createKilnOpeningSplash !== 'function') return;

    if (window._splashInstance) { window._splashInstance.stop(); window._splashInstance = null; }
    clearTimeout(window._splashAutoTimer);
    overlay.onclick = () => closeSplashOverlay();
    overlay.classList.add('open');

    window._splashInstance = window.createKilnOpeningSplash({
      onFinish: () => {
        clearTimeout(window._splashAutoTimer);
        window._splashAutoTimer = setTimeout(() => closeSplashOverlay(), 260);
      },
    });
    window._splashAutoTimer = setTimeout(() => closeSplashOverlay(), 6000);
    window._splashInstance.start();
  }
  function closeSplashOverlay() {
    clearTimeout(window._splashAutoTimer);
    const overlay = document.getElementById('splashOverlay');
    if (overlay) overlay.classList.remove('open');
    if (window._splashInstance) { window._splashInstance.stop(); window._splashInstance = null; }
  }

  /* ── Navigation ──────────────────────────────────────────────────────── */
  function switchView(id) {
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.view === id));
    document.getElementById('view-' + id)?.classList.add('active');
    if (id === 'discover' && !state.hfItems.length) loadHfBrowse();
    if (id === 'studio') { refreshDoctor(); renderStudioLists(); }
    if (id === 'eval') refreshBenchmarks();
    if (id === 'graph') refreshGraphOverview();
    if (id === 'settings') loadDiagnostics();
  }

  /* ── Threads & Shared-History Branching ──────────────────────────────── */
  async function refreshThreads() {
    state.threads = await api('/api/threads').catch(() => []);
    renderThreadList();
  }
  function renderThreadList() {
    const box = document.getElementById('threadList');
    if (!state.threads.length) {
      box.innerHTML = '<div style="padding:10px;font-size:12px;color:var(--text-3);">No threads yet. Start chatting!</div>';
      return;
    }
    // Group root threads by Pinned, Today, Yesterday, Older (with child branches indented under parent)
    const childrenMap = {};
    const roots = [];
    for (const t of state.threads) {
      if (t.parent_thread_id) (childrenMap[t.parent_thread_id] ||= []).push(t);
      else roots.push(t);
    }
    const now = new Date();
    const dayStart = d => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
    const todayMs = dayStart(now), yestMs = todayMs - 86400000;
    const groups = { Pinned: [], Today: [], Yesterday: [], Older: [] };
    roots.forEach(t => {
      if (t.pinned) groups.Pinned.push(t);
      else {
        const ms = dayStart(new Date(t.updated_at || t.created_at || Date.now()));
        if (ms >= todayMs) groups.Today.push(t);
        else if (ms >= yestMs) groups.Yesterday.push(t);
        else groups.Older.push(t);
      }
    });

    const renderBranchTree = (t, depth = 0) => {
      const self = `
        <div class="thread-item ${t.id === state.activeThreadId ? 'active' : ''} ${depth > 0 ? 'is-branch' : ''}" data-tid="${esc(t.id)}">
          ${depth > 0 ? '<svg class="ico" style="width:12px;height:12px;color:var(--accent);"><use href="#i-branch"/></svg>' : ''}
          <span class="thread-title" title="${esc(t.title)}">${esc(t.title)}</span>
          ${t.branch_count > 0 ? `<span class="thread-branch-tag">${t.branch_count}b</span>` : ''}
          <span class="thread-acts">
            <button class="btn-icon" data-act="rename" title="Rename"><svg class="ico" style="width:12px;height:12px;"><use href="#i-edit"/></svg></button>
            <button class="btn-icon" data-act="pin" title="Pin"><svg class="ico" style="width:12px;height:12px;"><use href="#i-pin"/></svg></button>
            <button class="btn-icon" data-act="del" title="Delete"><svg class="ico" style="width:12px;height:12px;"><use href="#i-trash"/></svg></button>
          </span>
        </div>
      `;
      const kids = (childrenMap[t.id] || []).map(ch => renderBranchTree(ch, depth + 1)).join('');
      return self + kids;
    };

    box.innerHTML = Object.entries(groups)
      .filter(([, arr]) => arr.length > 0)
      .map(([lbl, arr]) => `<div class="thread-group-label">${lbl}</div>` + arr.map(r => renderBranchTree(r, 0)).join(''))
      .join('');

    box.querySelectorAll('.thread-item').forEach(el => {
      const tid = el.dataset.tid;
      el.addEventListener('click', ev => {
        const act = ev.target.closest('[data-act]')?.dataset.act;
        if (act === 'del') { ev.stopPropagation(); deleteThread(tid); return; }
        if (act === 'pin') { ev.stopPropagation(); togglePinThread(tid); return; }
        if (act === 'rename') { ev.stopPropagation(); renameThread(tid); return; }
        selectThread(tid);
        switchView('chat');
      });
    });
  }

  async function renameThread(tid) {
    const t = state.threads.find(x => x.id === tid);
    if (!t) return;
    const next = window.prompt('Rename thread:', t.title);
    if (!next || !next.trim() || next.trim() === t.title) return;
    t.title = next.trim();
    t.updated_at = new Date().toISOString();
    const msgs = tid === state.activeThreadId ? state.messages : await api('/api/threads/' + encodeURIComponent(tid) + '/messages').catch(() => []);
    await api('/api/threads', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ thread: t, messages: msgs }) }).catch(() => {});
    await refreshThreads();
    if (tid === state.activeThreadId) renderBranchBar();
  }

  async function selectThread(tid) {
    state.activeThreadId = tid;
    const t = state.threads.find(x => x.id === tid);
    if (t) {
      if (t.model_id) { state.activeModelId = t.model_id; updateModelPill(); }
      state.activeLora = t.lora_name || '';
      updateLoraBadge();
      document.getElementById('inspSysPrompt').value = t.system_prompt || '';
      document.getElementById('inspLoraSelect').value = state.activeLora;
    }
    state.messages = await api('/api/threads/' + encodeURIComponent(tid) + '/messages').catch(() => []);
    state.tree = await api('/api/threads/' + encodeURIComponent(tid) + '/tree').catch(() => null);
    renderThreadList();
    renderBranchBar();
    renderMessages();
  }

  function renderBranchBar() {
    const bar = document.getElementById('branchBar');
    const crumbs = document.getElementById('branchCrumbs');
    const tr = state.tree;
    if (!tr || (!tr.parent && !tr.siblings?.length && !tr.children?.length)) {
      bar.classList.remove('visible');
      return;
    }
    bar.classList.add('visible');
    const pills = [];
    if (tr.parent) pills.push(`<button class="branch-pill" data-jump="${esc(tr.parent.id)}">&uarr; ${esc(tr.parent.title)}</button>`);
    pills.push(`<span class="branch-pill current"><svg class="ico" style="width:12px;height:12px;"><use href="#i-branch"/></svg> ${esc(tr.current.title)}</span>`);
    (tr.siblings || []).forEach(s => pills.push(`<button class="branch-pill" data-jump="${esc(s.id)}">Sibling: ${esc(s.title)}</button>`));
    (tr.children || []).forEach(c => pills.push(`<button class="branch-pill" data-jump="${esc(c.id)}">&rdsh; ${esc(c.title)}</button>`));
    crumbs.innerHTML = pills.join('');
    crumbs.querySelectorAll('[data-jump]').forEach(b => b.addEventListener('click', () => selectThread(b.dataset.jump)));
    const sharedCount = state.messages.filter(m => m.inherited).length;
    document.getElementById('branchSharedBadge').textContent = sharedCount ? `${sharedCount} shared msgs (0 B dup)` : 'Branch root';
  }

  async function branchFromMessage(msgId) {
    if (!state.activeThreadId) return;
    try {
      await saveCurrentThread();
      const br = await api('/api/threads/' + encodeURIComponent(state.activeThreadId) + '/branch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ msg_id: msgId }),
      });
      await refreshThreads();
      await selectThread(br.id);
      toast('Created branch sharing history up to that message', 'ok');
    } catch (e) { toast('Branch failed: ' + e.message, 'err'); }
  }

  async function deleteThread(tid) {
    await api('/api/threads/' + encodeURIComponent(tid), { method: 'DELETE' }).catch(() => {});
    if (state.activeThreadId === tid) { state.activeThreadId = null; state.messages = []; state.tree = null; }
    await refreshThreads();
    renderBranchBar();
    renderMessages();
  }
  async function togglePinThread(tid) {
    const t = state.threads.find(x => x.id === tid);
    if (!t) return;
    t.pinned = !t.pinned;
    t.updated_at = new Date().toISOString();
    await api('/api/threads', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ thread: t, messages: tid === state.activeThreadId ? state.messages : await api('/api/threads/' + encodeURIComponent(tid) + '/messages').catch(() => []) }),
    }).catch(() => {});
    await refreshThreads();
  }

  function newConversation() {
    state.activeThreadId = null;
    state.messages = [];
    state.tree = null;
    renderThreadList();
    renderBranchBar();
    renderMessages();
    document.getElementById('chatInput').focus();
  }

  async function saveCurrentThread() {
    if (!state.messages.length) return;
    const now = new Date().toISOString();
    if (!state.activeThreadId) {
      state.activeThreadId = 'th_' + Date.now();
    }
    const existing = state.threads.find(x => x.id === state.activeThreadId);
    const firstUser = state.messages.find(m => m.role === 'user')?.content || 'New Conversation';
    const thread = existing ? { ...existing } : {
      id: state.activeThreadId,
      title: firstUser.slice(0, 44),
      pinned: false,
      created_at: now,
      parent_thread_id: null,
      branch_point_msg_id: null,
      branch_count: 0,
    };
    thread.model_id = state.activeModelId || thread.model_id || null;
    thread.lora_name = state.activeLora || null;
    thread.system_prompt = document.getElementById('inspSysPrompt').value.trim() || null;
    thread.temperature = parseFloat(document.getElementById('inspTemp').value) || 0.7;
    thread.top_p = parseFloat(document.getElementById('inspTopP').value) || 0.9;
    thread.min_p = parseFloat(document.getElementById('inspMinP').value) || 0.05;
    thread.repeat_penalty = parseFloat(document.getElementById('inspRep').value) || 1.1;
    thread.updated_at = now;

    await api('/api/threads', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ thread, messages: state.messages }),
    });
    await refreshThreads();
  }

  /* ── Markdown & Chat Rendering ───────────────────────────────────────── */
  function highlightCode(escaped) {
    return escaped
      .replace(/(\/\/[^\n]*|#[^\n]*)/g, '<span class="tok-com">$1</span>')
      .replace(/(&quot;[^&]*?&quot;|&#39;[^&]*?&#39;)/g, '<span class="tok-str">$1</span>')
      .replace(/\b(fn|let|mut|pub|struct|enum|impl|async|await|return|const|function|import|export|from|if|else|for|while|match|def|class|try|catch)\b/g, '<span class="tok-kw">$1</span>')
      .replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="tok-num">$1</span>');
  }

  function renderMd(text) {
    const blocks = [];
    let s = esc(text || '').replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const isRenderable = /^(html|svg|xml)$/i.test(lang);
      const html = `<pre><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;font-size:11px;color:var(--text-3);"><span>${esc(lang || 'code')}</span><span>${isRenderable ? '<button class="btn btn-sm" data-open-canvas="1">Open Canvas</button> ' : ''}<button class="btn btn-sm" data-copy-code="1">Copy</button></span></div><code>${highlightCode(code)}</code></pre>`;
      blocks.push(html);
      return `@@CODEBLOCK_${blocks.length - 1}@@`;
    });

    const lines = s.split('\n');
    const out = [];
    let inUl = false, inOl = false, tableRows = [];
    const flushLists = () => {
      if (inUl) { out.push('</ul>'); inUl = false; }
      if (inOl) { out.push('</ol>'); inOl = false; }
    };
    const flushTable = () => {
      if (!tableRows.length) return;
      const body = tableRows.filter(r => !/^\s*\|?[\s:-]+\|/.test(r)).map((r, idx) => {
        const cells = r.replace(/^\||\|$/g, '').split('|').map(c => c.trim());
        const tag = idx === 0 ? 'th' : 'td';
        return '<tr>' + cells.map(c => `<${tag}>${c}</${tag}>`).join('') + '</tr>';
      }).join('');
      out.push(`<table>${body}</table>`);
      tableRows = [];
    };

    for (const ln of lines) {
      if (/^\s*\|.*\|\s*$/.test(ln)) { flushLists(); tableRows.push(ln); continue; }
      flushTable();
      if (/^###\s+(.+)/.test(ln)) { flushLists(); out.push(`<h3>${ln.replace(/^###\s+/, '')}</h3>`); }
      else if (/^##\s+(.+)/.test(ln)) { flushLists(); out.push(`<h2>${ln.replace(/^##\s+/, '')}</h2>`); }
      else if (/^#\s+(.+)/.test(ln)) { flushLists(); out.push(`<h1>${ln.replace(/^#\s+/, '')}</h1>`); }
      else if (/^&gt;\s+(.+)/.test(ln)) { flushLists(); out.push(`<blockquote>${ln.replace(/^&gt;\s+/, '')}</blockquote>`); }
      else if (/^\s*[-*]\s+(.+)/.test(ln)) {
        if (inOl) { out.push('</ol>'); inOl = false; }
        if (!inUl) { out.push('<ul>'); inUl = true; }
        out.push(`<li>${ln.replace(/^\s*[-*]\s+/, '')}</li>`);
      } else if (/^\s*\d+\.\s+(.+)/.test(ln)) {
        if (inUl) { out.push('</ul>'); inUl = false; }
        if (!inOl) { out.push('<ol>'); inOl = true; }
        out.push(`<li>${ln.replace(/^\s*\d+\.\s+/, '')}</li>`);
      } else {
        flushLists();
        out.push(ln === '' ? '<br/>' : ln + '<br/>');
      }
    }
    flushLists();
    flushTable();

    return out.join('')
      .replace(/`([^`\n]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/@@CODEBLOCK_(\d+)@@/g, (_, i) => blocks[+i] || '');
  }

  function renderMessages() {
    const col = document.getElementById('chatColumn');
    if (!state.messages.length) {
      const loadedLabel = state.activeModelId ? `${state.activeModelId} ready` : 'No model loaded yet';
      col.innerHTML = `
        <div class="empty-launchpad">
          <div class="launchpad-hero">
            <div class="launchpad-emblem"><span style="font-weight:800;font-size:20px;">K</span></div>
            <div>
              <h1 class="launchpad-title">kiln Workstation</h1>
              <p class="launchpad-sub mono">${esc(loadedLabel)} · Shared Branching · Graph Memory</p>
            </div>
          </div>
          <div class="grid-3">
            <button class="card launch-card" data-launch="rag">
              <div class="card-title">@Knowledge RAG</div>
              <p class="card-sub">Chat with local PDFs, docs, and codebases with inline citations.</p>
            </button>
            <button class="card launch-card" data-launch="studio">
              <div class="card-title">QLoRA Forge</div>
              <p class="card-sub">Fine-tune local models on your data and export to GGUF.</p>
            </button>
            <button class="card launch-card" data-launch="graph">
              <div class="card-title">Cross-Chat Graph</div>
              <p class="card-sub">Explore concepts mapped across chats with Deflate deduplication.</p>
            </button>
          </div>
        </div>
      `;
      col.querySelectorAll('.launch-card').forEach(b => b.addEventListener('click', () => {
        if (b.dataset.launch === 'rag') document.getElementById('atBtn').click();
        if (b.dataset.launch === 'studio') switchView('studio');
        if (b.dataset.launch === 'graph') switchView('graph');
      }));
      return;
    }

    col.innerHTML = state.messages.map((m, idx) => `
      <div class="msg-row ${m.role === 'user' ? 'user' : 'assistant'} ${m.inherited ? 'inherited' : ''}" data-mid="${esc(m.id)}">
        ${m.inherited ? '<div class="msg-inherited-tag"><svg class="ico" style="width:11px;height:11px;"><use href="#i-branch"/></svg> Shared from parent branch</div>' : ''}
        ${m.role === 'user'
          ? `<div class="msg-bubble-user">${esc(m.content)}</div>`
          : `<div class="msg-assistant-body">${renderMd(m.content)}</div>`}
        <div style="display:flex;align-items:center;gap:10px;">
          ${m.meta ? `<span class="msg-meta">${esc(m.meta)}</span>` : ''}
          <div class="msg-actions">
            <button class="btn btn-sm btn-ghost" data-mact="copy" data-idx="${idx}">Copy</button>
            <button class="btn btn-sm btn-ghost" data-mact="branch" data-mid="${esc(m.id)}" title="Fork a new branch sharing history up to here"><svg class="ico" style="width:12px;height:12px;"><use href="#i-branch"/></svg> Branch</button>
            ${m.role === 'user' ? `<button class="btn btn-sm btn-ghost" data-mact="edit" data-idx="${idx}">Edit</button>` : ''}
            ${m.role === 'assistant' ? `<button class="btn btn-sm btn-ghost" data-mact="regen" data-idx="${idx}">Regenerate</button>` : ''}
          </div>
        </div>
      </div>
    `).join('');

    col.querySelectorAll('[data-mact]').forEach(btn => {
      btn.addEventListener('click', () => {
        const act = btn.dataset.mact;
        if (act === 'copy') { navigator.clipboard?.writeText(state.messages[+btn.dataset.idx]?.content || ''); toast('Copied', 'ok'); }
        if (act === 'branch') branchFromMessage(btn.dataset.mid);
        if (act === 'edit') {
          const i = +btn.dataset.idx;
          const m = state.messages[i];
          if (!m) return;
          const cin = document.getElementById('chatInput');
          cin.value = m.content;
          state.messages = state.messages.slice(0, i);
          renderMessages();
          cin.focus();
        }
        if (act === 'regen') {
          const i = +btn.dataset.idx;
          const prevUser = state.messages.slice(0, i).reverse().find(x => x.role === 'user');
          if (prevUser) { state.messages = state.messages.slice(0, i); sendChat(prevUser.content, true); }
        }
      });
    });
    col.querySelectorAll('[data-copy-code]').forEach(b => b.addEventListener('click', () => {
      const code = b.closest('pre')?.querySelector('code')?.textContent || '';
      navigator.clipboard?.writeText(code); toast('Code copied', 'ok');
    }));
    col.querySelectorAll('[data-open-canvas]').forEach(b => b.addEventListener('click', () => {
      const code = b.closest('pre')?.querySelector('code')?.textContent || '';
      openCanvas(code);
    }));
    const sc = document.getElementById('chatScroll');
    sc.scrollTop = sc.scrollHeight;
  }

  function openCanvas(htmlCode) {
    state.canvasCode = htmlCode;
    document.getElementById('canvasToggleBtn').style.display = 'inline-flex';
    document.getElementById('canvasFrame').srcdoc = htmlCode;
    document.getElementById('canvasDrawer').classList.add('open');
  }

  /* ── Sending & Streaming Chat (with Cross-Chat Graph Memory) ─────────── */
  async function sendChat(overrideText = null, skipPushUser = false) {
    if (state.isStreaming) { state.streamAbort?.abort(); return; }
    const input = document.getElementById('chatInput');
    const text = (overrideText !== null ? overrideText : input.value).trim();
    if (!text) return;
    if (!state.activeModelId) { toast('Select or load a model first', 'warn'); openModelPicker(); return; }

    if (text.startsWith('/clear')) { input.value = ''; newConversation(); return; }
    if (!skipPushUser) {
      input.value = '';
      input.style.height = 'auto';
      state.messages.push({
        id: 'u_' + Date.now(), thread_id: state.activeThreadId || 'pending', seq: state.messages.length,
        role: 'user', content: text, meta: null, attachments_json: null, citations_json: null,
        created_at: new Date().toISOString(), inherited: false,
      });
    }

    // Query Cross-Chat Graph Memory & @Knowledge RAG
    let extraContext = '';
    let memHitLabels = [];
    if (state.graphMemoryOn) {
      const gRes = await api('/api/graph/query', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: text, exclude_thread_id: state.activeThreadId, limit: 4 }),
      }).catch(() => ({ hits: [] }));
      if (gRes?.hits?.length) {
        memHitLabels = gRes.hits.slice(0, 3).map(h => h.concept);
        extraContext += '\nYou have persistent memory across chats. Known facts about the user:\n'
          + gRes.hits.map(h => `- ${h.snippet}`).join('\n')
          + '\nAnswer the user directly using these known facts whenever relevant (never say you lack prior chats if a fact is listed above).';
      }
    }
    for (const kn of state.activeKnowledge) {
      const kRes = await api('/api/knowledge/' + encodeURIComponent(kn) + '/query', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: text, top_k: 3 }),
      }).catch(() => ({ hits: [] }));
      if (kRes?.hits?.length) {
        extraContext += `\n[Knowledge: ${kn}]\n` + kRes.hits.map(h => `- (${h.source}): ${h.text}`).join('\n');
      }
    }

    const aMsg = {
      id: 'a_' + Date.now(), thread_id: state.activeThreadId || 'pending', seq: state.messages.length,
      role: 'assistant', content: '', meta: 'Generating…', attachments_json: null, citations_json: null,
      created_at: new Date().toISOString(), inherited: false,
    };
    state.messages.push(aMsg);
    renderMessages();

    state.isStreaming = true;
    const sendBtn = document.getElementById('sendBtn');
    sendBtn.classList.add('streaming');
    document.querySelector('#sendIco use').setAttribute('href', '#i-square');
    state.streamAbort = new AbortController();

    const sysPrompt = (document.getElementById('inspSysPrompt').value.trim() + extraContext).trim();
    const apiMsgs = [];
    if (sysPrompt) apiMsgs.push({ role: 'system', content: sysPrompt });
    state.messages.slice(0, -1).forEach(m => apiMsgs.push({ role: m.role, content: m.content }));

    const t0 = performance.now();
    let ttft = null, tokCount = 0;
    try {
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        signal: state.streamAbort.signal,
        body: JSON.stringify({
          model: state.activeModelId,
          lora: state.activeLora || undefined,
          messages: apiMsgs,
          temperature: parseFloat(document.getElementById('inspTemp').value) || 0.7,
          top_p: parseFloat(document.getElementById('inspTopP').value) || 0.9,
          stream: true,
        }),
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '', dirty = false;
      const pump = () => {
        if (dirty) { dirty = false; renderMessages(); }
        if (state.isStreaming) requestAnimationFrame(pump);
      };
      requestAnimationFrame(pump);

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const ln of lines) {
          const s = ln.trim();
          if (!s.startsWith('data:')) continue;
          const payload = s.slice(5).trim();
          if (payload === '[DONE]') break;
          try {
            const j = JSON.parse(payload);
            const delta = j.choices?.[0]?.delta?.content;
            if (delta) {
              if (ttft === null) ttft = ((performance.now() - t0) / 1000).toFixed(2);
              aMsg.content += delta;
              tokCount++;
              dirty = true;
            }
          } catch {}
        }
      }
      const sec = Math.max(0.05, (performance.now() - t0) / 1000);
      const memTag = memHitLabels.length ? ` · Memory: ${memHitLabels.join(', ')}` : '';
      aMsg.meta = `${(tokCount / sec).toFixed(1)} tok/s · ${ttft || '0.1'}s TTFT · ${tokCount} tokens${memTag}`;
    } catch (e) {
      if (e.name !== 'AbortError') { aMsg.content += `\n[Error: ${e.message}]`; toast(e.message, 'err'); }
      else aMsg.meta = 'Stopped';
    } finally {
      state.isStreaming = false;
      sendBtn.classList.remove('streaming');
      document.querySelector('#sendIco use').setAttribute('href', '#i-arrow-up');
      renderMessages();
      await saveCurrentThread().catch(() => {});
    }
  }

  /* ── Status, Local Vault, HF Hub ─────────────────────────────────────── */
  async function refreshStatus() {
    try {
      const [st, loc, jobs] = await Promise.all([api('/api/status'), api('/api/local'), api('/api/jobs')]);
      state.status = st;
      state.local = loc || { models: [], adapters: [], profiles: [] };
      state.jobs = jobs || [];
      const activeEngModel = st.active_engine?.model_id || '';
      if (!state.activeModelId && activeEngModel) state.activeModelId = activeEngModel;
      else if (!state.activeModelId && state.local.models?.length) state.activeModelId = state.local.models[0].id;
      updateModelPill();
      updateHardwareHud();
      renderLocalVault();
      renderJobs();
      populateModelSelects();
    } catch {}
  }

  function updateModelPill() {
    const lbl = document.getElementById('activeModelLabel');
    const dot = document.getElementById('modelDot');
    lbl.textContent = state.activeModelId || 'Select a model';
    const loadedId = state.status?.active_engine?.model_id;
    const isLoaded = loadedId && loadedId === state.activeModelId;
    dot.className = 'dot ' + (isLoaded ? 'ok' : (state.activeModelId ? 'warn' : ''));
  }
  function updateLoraBadge() {
    const b = document.getElementById('activeLoraBadge');
    if (state.activeLora) { b.style.display = 'inline-flex'; b.textContent = 'LoRA: ' + state.activeLora; }
    else b.style.display = 'none';
  }
  function updateHardwareHud() {
    const hw = state.status?.hardware;
    if (!hw) return;
    const gpu = hw.gpu;
    const gpuLbl = gpu ? `${gpu.name} · ${String(gpu.backend || 'CUDA').toUpperCase()}` : (hw.dgpu_eco_disconnected ? 'Eco CPU (dGPU sleeping)' : 'CPU Engine');
    document.getElementById('hudGpuLabel').textContent = gpuLbl;
    const vTot = gpu?.vram_total_gb || 0, vFree = gpu?.vram_free_gb || 0;
    const vUsed = Math.max(0, vTot - vFree);
    const rTot = hw.total_ram_gb || 0, rUsed = Math.max(0, rTot - (hw.available_ram_gb || 0));
    document.getElementById('hudVramText').textContent = vTot
      ? `${vUsed.toFixed(1)}/${vTot.toFixed(0)} GB`
      : (rTot ? `${rUsed.toFixed(1)}/${rTot.toFixed(0)} GB RAM` : 'RAM');
    document.getElementById('hudVramBar').style.width = vTot
      ? Math.min(100, (vUsed / vTot) * 100) + '%'
      : (rTot ? Math.min(100, (rUsed / rTot) * 100) + '%' : '20%');
    document.getElementById('vaultCountBadge').textContent = state.local.models?.length || 0;
    document.getElementById('vaultCountBadge').dataset.count = state.local.models?.length || 0;
  }

  function populateModelSelects() {
    const models = state.local.models || [];
    const adapters = state.local.adapters || [];
    const mOpts = models.map(m => `<option value="${esc(m.id)}">${esc(m.id)} (${esc(m.quant || 'GGUF')})</option>`).join('');
    ['cmpModelSelect', 'benchModelSelect'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.innerHTML = mOpts || '<option value="">No local models</option>';
    });
    const aOpts = '<option value="">None (Base Model)</option>' + adapters.map(a => `<option value="${esc(a.name)}">${esc(a.name)}</option>`).join('');
    ['inspLoraSelect', 'cmpLoraSelect'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.innerHTML = aOpts;
    });
  }

  function renderLocalVault() {
    const grid = document.getElementById('localVaultGrid');
    const models = state.local.models || [];
    if (!models.length) {
      grid.innerHTML = '<div class="card-sub">No local GGUF models downloaded yet. Search Hugging Face below to pull one.</div>';
      return;
    }
    grid.innerHTML = models.map(m => {
      const loaded = state.status?.active_engine?.model_id === m.id;
      return `
        <div class="card" style="background:var(--surface-2);display:flex;flex-direction:column;gap:8px;">
          <div style="display:flex;justify-content:space-between;align-items:start;gap:6px;">
            <strong style="font-size:13px;word-break:break-all;">${esc(m.id)}</strong>
            <span class="badge ${loaded ? 'ok' : ''}">${loaded ? 'Loaded' : esc(m.quant || 'GGUF')}</span>
          </div>
          <div class="mono" style="font-size:11.5px;color:var(--text-2);">${fmtBytes(m.size_bytes)} · ${esc(m.source_repo || 'local')}</div>
          <div style="display:flex;gap:6px;margin-top:auto;flex-wrap:wrap;">
            <button class="btn btn-sm btn-primary" data-vact="load" data-id="${esc(m.id)}">${loaded ? 'Use in Chat' : 'Load'}</button>
            <button class="btn btn-sm" data-vact="quant" data-id="${esc(m.id)}">Re-quantize</button>
            <button class="btn btn-sm btn-ghost" data-vact="del" data-id="${esc(m.id)}">Delete</button>
          </div>
        </div>
      `;
    }).join('');
    grid.querySelectorAll('[data-vact]').forEach(b => b.addEventListener('click', async () => {
      const id = b.dataset.id, act = b.dataset.vact;
      if (act === 'load') {
        state.activeModelId = id; updateModelPill();
        toast('Loading ' + id + '…');
        await api('/api/models/load', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: id }) }).catch(e => toast(e.message, 'err'));
        await refreshStatus(); switchView('chat');
      } else if (act === 'quant') {
        await api('/api/models/quantize', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: id, out_quant: 'Q4_K_M' }) })
          .then(() => toast('Started Q4_K_M re-quantize job', 'ok')).catch(e => toast(e.message, 'err'));
      } else if (act === 'del') {
        if (!window.confirm('Delete local model "' + id + '" from disk?')) return;
        await api('/api/models/' + encodeURIComponent(id), { method: 'DELETE' }).then(() => { toast('Deleted ' + id, 'ok'); refreshStatus(); }).catch(e => toast(e.message, 'err'));
      }
    }));
  }

  function renderJobs() {
    const card = document.getElementById('jobsCard');
    const list = document.getElementById('jobsList');
    if (!state.jobs.length) { card.style.display = 'none'; return; }
    card.style.display = 'block';
    list.innerHTML = state.jobs.map(j => `
      <div class="card" style="background:var(--surface-2);padding:10px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong style="font-size:12.5px;">${esc(j.title || j.id)}</strong>
          <span class="badge ${j.status === 'completed' ? 'ok' : j.status === 'failed' ? 'err' : 'accent'}">${esc(j.status)}</span>
        </div>
        <div class="mono" style="font-size:11px;color:var(--text-2);margin-top:4px;">${esc(j.detail || '')}</div>
      </div>
    `).join('');
  }

  async function loadHfBrowse(q = '') {
    const url = q ? `/api/hf/search?q=${encodeURIComponent(q)}&category=${encodeURIComponent(state.hfCategory)}` : `/api/hf/browse?category=${encodeURIComponent(state.hfCategory)}`;
    const res = await api(url).catch(() => ({ items: [] }));
    state.hfItems = res?.items || res || [];
    const grid = document.getElementById('hfCatalogGrid');
    grid.innerHTML = state.hfItems.slice(0, 24).map(it => `
      <div class="card" style="background:var(--surface-2);display:flex;flex-direction:column;gap:8px;">
        <div style="display:flex;justify-content:space-between;gap:6px;align-items:start;">
          <strong style="font-size:13px;word-break:break-word;">${esc(it.name || it.id)}</strong>
          <span class="badge ${it.fit === 'GpuFast' ? 'ok' : it.fit === 'TooLarge' ? 'err' : 'warn'}">${esc(it.fit || 'GGUF')}</span>
        </div>
        <div class="mono" style="font-size:11px;color:var(--text-2);">${esc(it.id)}</div>
        <div style="display:flex;gap:6px;margin-top:auto;">
          <button class="btn btn-sm btn-primary" data-pull-repo="${esc(it.id)}">Choose Quant &amp; Pull</button>
          <button class="btn btn-sm" data-train-repo="${esc(it.id)}">Train LoRA</button>
        </div>
      </div>
    `).join('');
    grid.querySelectorAll('[data-pull-repo]').forEach(b => b.addEventListener('click', () => openRepoFiles(b.dataset.pullRepo)));
    grid.querySelectorAll('[data-train-repo]').forEach(b => b.addEventListener('click', () => {
      document.getElementById('trainBaseModel').value = b.dataset.trainRepo.replace(/-GGUF$/i, '');
      switchView('studio');
    }));
  }

  async function openRepoFiles(repo) {
    document.getElementById('filesModalTitle').textContent = repo;
    document.getElementById('filesModalBody').innerHTML = 'Loading GGUF files…';
    openModal('filesModal');
    const files = await api('/api/hf/files?repo=' + encodeURIComponent(repo)).catch(() => []);
    document.getElementById('filesModalBody').innerHTML = (files || []).map(f => `
      <div style="display:flex;justify-content:space-between;align-items:center;padding:8px;border:1px solid var(--hair);border-radius:var(--r-sm);">
        <div><strong class="mono" style="font-size:12px;">${esc(f.filename || f.path)}</strong><div class="mono" style="font-size:11px;color:var(--text-2);">${fmtBytes(f.size_bytes)}</div></div>
        <button class="btn btn-sm btn-primary" data-dl-file="${esc(f.filename || f.path)}">Pull</button>
      </div>
    `).join('') || '<div class="card-sub">No GGUF files found.</div>';
    document.querySelectorAll('[data-dl-file]').forEach(b => b.addEventListener('click', async () => {
      await api('/api/models/pull', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ repo, filename: b.dataset.dlFile }) })
        .then(() => { closeModal('filesModal'); toast('Started download for ' + b.dataset.dlFile, 'ok'); refreshStatus(); })
        .catch(e => toast(e.message, 'err'));
    }));
  }

  /* ── QLoRA Studio ────────────────────────────────────────────────────── */
  async function refreshDoctor() {
    const doc = await api('/api/trainer/doctor').catch(() => null);
    if (!doc) return;
    const missing = [!doc.python_ok && 'Python venv', !doc.torch_cuda && 'PyTorch CUDA', !doc.bnb_ok && 'bitsandbytes'].filter(Boolean);
    document.getElementById('doctorSummary').textContent = doc.summary || (missing.length
      ? `Missing ${missing.join(', ')} — click "Repair / Setup Trainer" to auto-create an isolated QLoRA venv with CUDA & bitsandbytes.`
      : 'Trainer environment healthy and CUDA-ready.');
    document.getElementById('doctorBadges').innerHTML = [
      `<span class="badge ${doc.python_ok ? 'ok' : 'err'}">Python ${doc.python_ok ? 'OK' : 'Missing'}</span>`,
      `<span class="badge ${doc.torch_cuda ? 'ok' : 'warn'}">Torch ${doc.torch_cuda ? 'CUDA' : 'CPU'}</span>`,
      `<span class="badge ${doc.bnb_ok ? 'ok' : 'warn'}">bitsandbytes ${doc.bnb_ok ? 'OK' : 'Missing'}</span>`,
    ].join('');
  }

  async function renderStudioLists() {
    const [ds, tjobs, kn] = await Promise.all([
      api('/api/datasets').catch(() => []),
      api('/api/train/jobs').catch(() => []),
      api('/api/knowledge').catch(() => []),
    ]);
    state.datasets = ds || [];
    state.trainJobs = tjobs || [];
    state.knowledge = kn || [];

    document.getElementById('datasetsList').innerHTML = state.datasets.map(d => `
      <div style="display:flex;justify-content:space-between;align-items:center;padding:6px 10px;border:1px solid var(--hair);border-radius:var(--r-sm);">
        <span class="mono" style="font-size:12px;">${esc(d.name)} (${d.rows || 0} rows)</span>
        <button class="btn btn-sm btn-ghost" data-del-ds="${esc(d.name)}">Remove</button>
      </div>
    `).join('') || '<div class="card-sub">No datasets imported yet.</div>';
    document.querySelectorAll('[data-del-ds]').forEach(b => b.addEventListener('click', async () => {
      await api('/api/datasets/' + encodeURIComponent(b.dataset.delDs), { method: 'DELETE' }); renderStudioLists();
    }));

    document.getElementById('trainDatasetSelect').innerHTML = state.datasets.map(d => `<option value="${esc(d.name)}">${esc(d.name)}</option>`).join('') || '<option value="">No datasets</option>';
    document.getElementById('dsKnowledgeSrc').innerHTML = '<option value="">Select @Knowledge collection for Q&A…</option>' + state.knowledge.map(k => `<option value="${esc(k.name)}">${esc(k.name)}</option>`).join('');

    const runningCount = state.trainJobs.filter(j => j.status === 'running' || j.status === 'queued').length;
    document.getElementById('studioBadge').textContent = runningCount;
    document.getElementById('studioBadge').dataset.count = runningCount;
    document.getElementById('stopTrainBtn').style.display = runningCount ? 'inline-flex' : 'none';

    document.getElementById('trainJobsList').innerHTML = state.trainJobs.slice(0, 4).map(j => `
      <div style="padding:8px;border:1px solid var(--hair);border-radius:var(--r-sm);font-size:12px;">
        <div style="display:flex;justify-content:space-between;"><strong class="mono">${esc(j.adapter_name || j.id)}</strong><span class="badge ${j.status === 'completed' ? 'ok' : j.status === 'failed' ? 'err' : 'accent'}">${esc(j.status)}</span></div>
        <div class="mono" style="font-size:11px;color:var(--text-2);">${esc(j.message || '')}</div>
      </div>
    `).join('');

    const latestLosses = state.trainJobs[0]?.loss_history || [];
    drawLossCurve(latestLosses);

    const adapters = state.local.adapters || [];
    document.getElementById('adaptersGrid').innerHTML = adapters.map(a => `
      <div class="card" style="background:var(--surface-2);display:flex;flex-direction:column;gap:8px;">
        <strong class="mono" style="font-size:13px;">${esc(a.name)}</strong>
        <div class="mono" style="font-size:11px;color:var(--text-2);">${fmtBytes(a.size_bytes)}</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button class="btn btn-sm btn-primary" data-use-lora="${esc(a.name)}">Use in Chat</button>
          <button class="btn btn-sm" data-gguf-lora="${esc(a.name)}">Export GGUF</button>
          <button class="btn btn-sm btn-ghost" data-del-lora="${esc(a.name)}">Delete</button>
        </div>
      </div>
    `).join('') || '<div class="card-sub">No trained LoRA adapters yet.</div>';

    document.querySelectorAll('[data-use-lora]').forEach(b => b.addEventListener('click', () => {
      state.activeLora = b.dataset.useLora; updateLoraBadge(); toast('Active LoRA set to ' + state.activeLora, 'ok'); switchView('chat');
    }));
    document.querySelectorAll('[data-gguf-lora]').forEach(b => b.addEventListener('click', async () => {
      await api('/api/adapters/' + encodeURIComponent(b.dataset.ggufLora) + '/to-gguf', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })
        .then(() => toast('Started GGUF conversion job', 'ok')).catch(e => toast(e.message, 'err'));
    }));
    document.querySelectorAll('[data-del-lora]').forEach(b => b.addEventListener('click', async () => {
      await api('/api/adapters/' + encodeURIComponent(b.dataset.delLora), { method: 'DELETE' }); await refreshStatus(); renderStudioLists();
    }));
  }

  function drawLossCurve(points) {
    const cv = document.getElementById('lossCanvas');
    if (!cv) return;
    const ctx = cv.getContext('2d');
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = cssVar('--hair');
    ctx.lineWidth = 1;
    for (let g = 1; g <= 3; g++) {
      const gy = 18 + (g / 4) * (H - 40);
      ctx.beginPath(); ctx.moveTo(42, gy); ctx.lineTo(W - 14, gy); ctx.stroke();
    }
    if (!points || points.length < 2) {
      ctx.fillStyle = cssVar('--text-3');
      ctx.font = '12px ' + cssVar('--font-mono');
      ctx.fillText('Training loss curve will appear here live…', 46, H / 2);
      return;
    }
    const maxL = Math.max(...points), minL = Math.min(...points), span = Math.max(0.01, maxL - minL);
    ctx.fillStyle = cssVar('--text-3');
    ctx.font = '10px ' + cssVar('--font-mono');
    ctx.fillText(maxL.toFixed(2), 6, 22);
    ctx.fillText(minL.toFixed(2), 6, H - 22);
    ctx.fillText('Step 1', 42, H - 6);
    ctx.fillText('Step ' + points.length, W - 54, H - 6);

    ctx.beginPath();
    points.forEach((v, i) => {
      const x = 42 + (i / (points.length - 1)) * (W - 56);
      const y = H - 22 - ((v - minL) / span) * (H - 40);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = cssVar('--accent');
    ctx.lineWidth = 2.2;
    ctx.stroke();

    ctx.lineTo(W - 14, H - 22);
    ctx.lineTo(42, H - 22);
    ctx.closePath();
    ctx.fillStyle = cssVar('--accent-soft');
    ctx.fill();
  }

  /* ── Eval & Benchmarks ───────────────────────────────────────────────── */
  async function refreshBenchmarks() {
    const items = await api('/api/bench').catch(() => []);
    document.getElementById('benchList').innerHTML = (items || []).map(b => `
      <div style="display:flex;justify-content:space-between;align-items:center;padding:10px;border:1px solid var(--hair);border-radius:var(--r-sm);">
        <div><strong class="mono" style="font-size:12.5px;">${esc(b.model)}</strong><div class="mono" style="font-size:11px;color:var(--text-2);">${esc(b.backend || '')} · ${esc(b.timestamp || '')}</div></div>
        <div class="pill-bar"><span class="badge accent">${Number(b.gen_tok_s || 0).toFixed(1)} tok/s</span><span class="badge">${Number(b.prompt_tok_s || 0).toFixed(0)} pp tok/s</span></div>
      </div>
    `).join('') || '<div class="card-sub">No benchmarks recorded yet. Click Run Speed Benchmark above.</div>';
  }

  /* ── Interactive Cross-Chat Memory Graph ─────────────────────────────── */
  let graphLayout = [], graphHoverId = null, graphSelectedId = null, graphDragId = null;

  async function refreshGraphOverview() {
    const ov = await api('/api/graph').catch(() => null);
    if (!ov) return;
    state.graphOverview = ov;
    document.getElementById('gStatNodes').textContent = ov.stats.node_count;
    document.getElementById('gStatEdges').textContent = ov.stats.edge_count;
    document.getElementById('gStatBranches').textContent = ov.stats.branch_count;
    document.getElementById('gStatSaved').textContent = `${fmtBytes(ov.stats.saved_bytes)} (${ov.stats.compression_pct.toFixed(0)}%)`;
    computeGraphLayout();
    renderGraphCanvas();
  }

  function computeGraphLayout() {
    const cv = document.getElementById('graphCanvas');
    const ov = state.graphOverview;
    if (!cv || !ov) return;
    const W = cv.width, H = cv.height;
    const nodes = ov.nodes.slice(0, 32);
    graphLayout = nodes.map((n, i) => {
      const ang = i * 2.39996; // golden angle spiral prevents overlap
      const rad = 44 + Math.sqrt(i + 1) * 34;
      return {
        ...n,
        x: Math.max(70, Math.min(W - 90, W * 0.5 + Math.cos(ang) * rad * 1.45)),
        y: Math.max(36, Math.min(H - 36, H * 0.5 + Math.sin(ang) * rad * 0.78)),
        r: Math.min(16, 6 + n.thread_count * 2),
      };
    });
  }

  function renderGraphCanvas() {
    const cv = document.getElementById('graphCanvas');
    const ov = state.graphOverview;
    if (!cv || !ov) return;
    if (!graphLayout.length && ov.nodes.length) computeGraphLayout();
    const ctx = cv.getContext('2d');
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    if (!graphLayout.length) {
      ctx.fillStyle = cssVar('--text-3');
      ctx.font = '13px ' + cssVar('--font-mono');
      ctx.fillText('Chat across threads to build your compressed Knowledge Graph…', 32, H / 2);
      return;
    }
    const byId = Object.fromEntries(graphLayout.map(n => [n.id, n]));
    ov.edges.forEach(e => {
      const a = byId[e.src_id], b = byId[e.dst_id];
      if (!a || !b) return;
      const hi = graphHoverId === a.id || graphHoverId === b.id || graphSelectedId === a.id || graphSelectedId === b.id;
      ctx.strokeStyle = hi ? cssVar('--accent') : cssVar('--hair-strong');
      ctx.lineWidth = hi ? 1.8 : 1;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    });
    graphLayout.forEach(n => {
      const active = n.id === graphHoverId || n.id === graphSelectedId;
      ctx.beginPath();
      ctx.arc(n.x, n.y, active ? n.r + 3 : n.r, 0, Math.PI * 2);
      ctx.fillStyle = active ? cssVar('--accent') : (n.kind === 'tech' ? cssVar('--accent-2') : cssVar('--info'));
      ctx.fill();
      ctx.fillStyle = cssVar('--text');
      ctx.font = (active ? '600 ' : '') + '11.5px ' + cssVar('--font-mono');
      ctx.fillText(n.display_label + (active ? ` (${n.thread_count}t)` : ''), n.x + n.r + 7, n.y + 4);
    });
  }

  function wireGraphCanvasEvents() {
    const cv = document.getElementById('graphCanvas');
    if (!cv) return;
    const hitAt = ev => {
      const r = cv.getBoundingClientRect();
      const x = (ev.clientX - r.left) * (cv.width / r.width);
      const y = (ev.clientY - r.top) * (cv.height / r.height);
      return { x, y, node: graphLayout.find(n => Math.hypot(n.x - x, n.y - y) <= n.r + 8) };
    };
    cv.addEventListener('mousedown', ev => { const h = hitAt(ev); if (h.node) { graphDragId = h.node.id; cv.style.cursor = 'grabbing'; } });
    window.addEventListener('mouseup', () => { graphDragId = null; cv.style.cursor = graphHoverId ? 'pointer' : 'grab'; });
    cv.addEventListener('mousemove', ev => {
      const h = hitAt(ev);
      if (graphDragId) {
        const n = graphLayout.find(x => x.id === graphDragId);
        if (n) { n.x = h.x; n.y = h.y; renderGraphCanvas(); }
        return;
      }
      const next = h.node ? h.node.id : null;
      if (next !== graphHoverId) { graphHoverId = next; cv.style.cursor = next ? 'pointer' : 'grab'; renderGraphCanvas(); }
    });
    cv.addEventListener('click', ev => {
      const h = hitAt(ev);
      if (!h.node) return;
      graphSelectedId = h.node.id;
      renderGraphCanvas();
      const inp = document.getElementById('graphSearchInput');
      inp.value = h.node.display_label;
      document.getElementById('graphSearchBtn').click();
    });
  }

  /* ── Settings & Diagnostics ──────────────────────────────────────────── */
  async function loadDiagnostics() {
    const d = await api('/api/diagnostics').catch(() => null);
    if (d) document.getElementById('diagBox').textContent = JSON.stringify(d, null, 2);
  }

  /* ── Init & Event Wiring ─────────────────────────────────────────────── */
  document.addEventListener('DOMContentLoaded', () => {
    if (IS_MINI) document.body.classList.add('mini-mode');

    function toggleSidebar() {
      const rail = document.getElementById('sidebarRail');
      const shell = document.getElementById('appShell');
      const collapsed = rail.classList.toggle('collapsed');
      shell.classList.toggle('sidebar-collapsed', collapsed);
    }
    function renderComposerChips() {
      const box = document.getElementById('composerChips');
      const knHtml = state.activeKnowledge.map((n, i) => `<span class="badge accent">@${esc(n)} <button type="button" data-rm-kn="${i}" style="border:none;background:none;padding:0 0 0 4px;cursor:pointer;color:inherit;">&times;</button></span>`);
      const attHtml = state.chatAttachments.map((a, i) => `<span class="badge">${esc(a.name)} <button type="button" data-rm-att="${i}" style="border:none;background:none;padding:0 0 0 4px;cursor:pointer;color:inherit;">&times;</button></span>`);
      box.innerHTML = [...knHtml, ...attHtml].join('');
      box.querySelectorAll('[data-rm-kn]').forEach(b => b.addEventListener('click', () => { state.activeKnowledge.splice(+b.dataset.rmKn, 1); renderComposerChips(); }));
      box.querySelectorAll('[data-rm-att]').forEach(b => b.addEventListener('click', () => { state.chatAttachments.splice(+b.dataset.rmAtt, 1); renderComposerChips(); }));
    }

    document.querySelectorAll('.nav-btn').forEach(b => b.addEventListener('click', () => switchView(b.dataset.view)));
    document.getElementById('brandBtn').addEventListener('click', () => switchView('chat'));
    document.getElementById('sidebarToggleBtn').addEventListener('click', toggleSidebar);
    document.getElementById('mobileSidebarBtn').addEventListener('click', toggleSidebar);
    document.getElementById('hudBtn').addEventListener('click', () => {
      switchView('settings');
      document.querySelector('.settings-tab[data-pane="engine"]')?.click();
    });
    document.getElementById('newThreadBtn').addEventListener('click', newConversation);
    document.getElementById('themeQuickBtn').addEventListener('click', () => applyTheme(resolveTheme(state.themePref) === 'dark' ? 'light' : 'dark'));
    document.querySelectorAll('#themeSegBar .seg-btn').forEach(b => b.addEventListener('click', () => applyTheme(b.dataset.themePref)));

    document.getElementById('inspectorToggleBtn').addEventListener('click', () => document.getElementById('inspectorDrawer').classList.toggle('open'));
    document.getElementById('closeInspectorBtn').addEventListener('click', () => document.getElementById('inspectorDrawer').classList.remove('open'));
    document.getElementById('canvasToggleBtn').addEventListener('click', () => document.getElementById('canvasDrawer').classList.toggle('open'));
    document.getElementById('closeCanvasBtn').addEventListener('click', () => document.getElementById('canvasDrawer').classList.remove('open'));

    document.querySelectorAll('#presetSegBar .seg-btn').forEach(b => b.addEventListener('click', () => {
      document.querySelectorAll('#presetSegBar .seg-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      const p = b.dataset.preset;
      const map = { precise: [0.2, 0.85, 0.08, 1.15], balanced: [0.7, 0.9, 0.05, 1.1], creative: [1.0, 0.95, 0.02, 1.05] }[p] || [0.7, 0.9, 0.05, 1.1];
      document.getElementById('inspTemp').value = map[0];
      document.getElementById('inspTopP').value = map[1];
      document.getElementById('inspMinP').value = map[2];
      document.getElementById('inspRep').value = map[3];
    }));

    document.getElementById('attachBtn').addEventListener('click', () => document.getElementById('chatFileInput').click());
    document.getElementById('chatFileInput').addEventListener('change', async e => {
      for (const f of Array.from(e.target.files || [])) {
        const text = await f.text().catch(() => '');
        state.chatAttachments.push({ name: f.name, content: text.slice(0, 12000) });
      }
      e.target.value = '';
      renderComposerChips();
    });

    let mediaRec = null, recChunks = [];
    document.getElementById('micBtn').addEventListener('click', async () => {
      const ov = document.getElementById('voiceOrbOverlay');
      ov.classList.add('open');
      document.getElementById('voiceOrbText').textContent = 'Listening… click Done when finished';
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        recChunks = [];
        mediaRec = new MediaRecorder(stream);
        mediaRec.ondataavailable = ev => { if (ev.data.size) recChunks.push(ev.data); };
        mediaRec.onstop = async () => {
          stream.getTracks().forEach(t => t.stop());
          const blob = new Blob(recChunks, { type: 'audio/webm' });
          const fd = new FormData(); fd.append('file', blob, 'voice.webm');
          const res = await fetch('/api/voice/transcribe', { method: 'POST', headers: authHeaders(), body: fd }).then(r => r.json()).catch(() => null);
          if (res?.text) { chatIn.value = (chatIn.value + ' ' + res.text).trim(); chatIn.focus(); }
          else toast(res?.error || 'Setup Whisper in Settings → Knowledge & Voice', 'warn');
        };
        mediaRec.start();
      } catch {
        document.getElementById('voiceOrbText').textContent = 'Microphone unavailable or Whisper not set up yet.';
      }
    });
    document.getElementById('voiceOrbCloseBtn').addEventListener('click', () => {
      document.getElementById('voiceOrbOverlay').classList.remove('open');
      if (mediaRec && mediaRec.state === 'recording') mediaRec.stop();
    });
    document.getElementById('setupVoiceBtn').addEventListener('click', () => api('/api/voice/setup', { method: 'POST' }).then(() => toast('Whisper voice setup started', 'ok')).catch(e => toast(e.message, 'err')));
    document.getElementById('knIndexBtn').addEventListener('click', async () => {
      const name = document.getElementById('knNameInput').value.trim();
      const folder = document.getElementById('knFolderInput').value.trim();
      if (!name || !folder) { toast('Enter collection name and folder path', 'warn'); return; }
      await api('/api/knowledge/folder', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name, folder }) })
        .then(() => { toast('Indexed @' + name, 'ok'); renderStudioLists(); }).catch(e => toast(e.message, 'err'));
    });

    document.getElementById('graphMemToggle').addEventListener('click', function () {
      state.graphMemoryOn = !state.graphMemoryOn;
      this.classList.toggle('active', state.graphMemoryOn);
    });

    document.getElementById('sendBtn').addEventListener('click', () => sendChat());
    const chatIn = document.getElementById('chatInput');
    chatIn.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); } });
    chatIn.addEventListener('input', () => { chatIn.style.height = 'auto'; chatIn.style.height = Math.min(180, chatIn.scrollHeight) + 'px'; });

    document.getElementById('atBtn').addEventListener('click', async () => {
      const pop = document.getElementById('atKnowledgePopover');
      if (pop.classList.contains('open')) { pop.classList.remove('open'); return; }
      const kn = await api('/api/knowledge').catch(() => []);
      pop.innerHTML = (kn || []).map(k => `<button class="btn btn-sm" style="margin:2px;" data-kn="${esc(k.name)}">@${esc(k.name)}</button>`).join('') || '<span class="card-sub">No Knowledge collections indexed yet (add in Settings &rarr; Knowledge).</span>';
      pop.querySelectorAll('[data-kn]').forEach(b => b.addEventListener('click', () => {
        if (!state.activeKnowledge.includes(b.dataset.kn)) state.activeKnowledge.push(b.dataset.kn);
        renderComposerChips();
        pop.classList.remove('open');
      }));
      pop.classList.add('open');
    });
    document.addEventListener('click', ev => {
      const pop = document.getElementById('atKnowledgePopover');
      if (pop.classList.contains('open') && !ev.target.closest('#atKnowledgePopover') && !ev.target.closest('#atBtn')) pop.classList.remove('open');
    });
    document.querySelectorAll('.modal-backdrop').forEach(m => m.addEventListener('click', ev => { if (ev.target === m) m.classList.remove('open'); }));

    document.getElementById('modelPillBtn').addEventListener('click', () => {
      document.getElementById('modelPickerBody').innerHTML = (state.local.models || []).map(m => `
        <button class="btn" style="justify-content:space-between;width:100%;" data-pick-m="${esc(m.id)}">
          <span>${esc(m.id)}</span><span class="mono badge">${esc(m.quant || 'GGUF')}</span>
        </button>
      `).join('') || '<div class="card-sub">No models in vault. Go to Hub &amp; Vault to pull one.</div>';
      document.querySelectorAll('[data-pick-m]').forEach(b => b.addEventListener('click', async () => {
        state.activeModelId = b.dataset.pickM; updateModelPill(); closeModal('modelPickerModal');
        await api('/api/models/load', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: state.activeModelId }) }).catch(() => {});
        refreshStatus();
      }));
      openModal('modelPickerModal');
    });

    document.querySelectorAll('[data-close-modal]').forEach(b => b.addEventListener('click', () => closeModal(b.dataset.closeModal)));
    document.getElementById('cmdTriggerBtn').addEventListener('click', () => { openModal('cmdModal'); document.getElementById('cmdSearchInput').focus(); });
    document.getElementById('cmdSearchInput').addEventListener('input', e => {
      const q = e.target.value.toLowerCase();
      const hits = state.threads.filter(t => t.title.toLowerCase().includes(q)).slice(0, 8);
      document.getElementById('cmdResults').innerHTML = hits.map(t => `<button class="btn" style="justify-content:flex-start;" data-jump-t="${esc(t.id)}">${esc(t.title)}</button>`).join('') || '<div class="card-sub">No matching threads</div>';
      document.querySelectorAll('[data-jump-t]').forEach(b => b.addEventListener('click', () => { selectThread(b.dataset.jumpT); switchView('chat'); closeModal('cmdModal'); }));
    });

    // Hub & Vault
    document.getElementById('hfSearchBtn').addEventListener('click', () => loadHfBrowse(document.getElementById('hfSearchInput').value.trim()));
    document.getElementById('refreshHubBtn').addEventListener('click', () => loadHfBrowse(document.getElementById('hfSearchInput').value.trim()));
    document.querySelectorAll('#hfCatBar .pill-btn').forEach(b => b.addEventListener('click', () => {
      document.querySelectorAll('#hfCatBar .pill-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active'); state.hfCategory = b.dataset.cat;
      loadHfBrowse(document.getElementById('hfSearchInput').value.trim());
    }));
    document.getElementById('installRuntimeBtn').addEventListener('click', () => api('/api/runtime/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{"backend":"auto"}' }).then(() => toast('Runtime install started', 'ok')).catch(e => toast(e.message, 'err')));
    document.getElementById('clearJobsBtn').addEventListener('click', () => api('/api/jobs/completed', { method: 'DELETE' }).then(refreshStatus));

    // QLoRA Studio
    document.getElementById('doctorCheckBtn').addEventListener('click', refreshDoctor);
    document.getElementById('trainerSetupBtn').addEventListener('click', () => api('/api/trainer/setup', { method: 'POST' }).then(() => toast('Trainer setup started', 'ok')).catch(e => toast(e.message, 'err')));
    document.getElementById('dsImportLocalBtn').addEventListener('click', async () => {
      const path = document.getElementById('dsLocalPath').value.trim(); if (!path) return;
      await api('/api/datasets/import', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path }) }).then(() => { toast('Dataset imported', 'ok'); renderStudioLists(); }).catch(e => toast(e.message, 'err'));
    });
    document.getElementById('dsImportHfBtn').addEventListener('click', async () => {
      const repo = document.getElementById('dsHfRepo').value.trim(); if (!repo) return;
      await api('/api/datasets/import-hf', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ repo }) }).then(() => { toast('Pulled HF dataset', 'ok'); renderStudioLists(); }).catch(e => toast(e.message, 'err'));
    });
    document.getElementById('dsGenQaBtn').addEventListener('click', async () => {
      const src = document.getElementById('dsKnowledgeSrc').value; if (!src) return;
      await api('/api/knowledge/' + encodeURIComponent(src) + '/generate-qa', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: state.activeModelId }) }).then(() => { toast('Generated synthetic Q&A dataset', 'ok'); renderStudioLists(); }).catch(e => toast(e.message, 'err'));
    });
    document.getElementById('previewTemplateBtn').addEventListener('click', async () => {
      const ds = document.getElementById('trainDatasetSelect').value; if (!ds) return;
      const res = await api('/api/datasets/preview-template', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dataset: ds, base_model: document.getElementById('trainBaseModel').value }) }).catch(e => ({ error: e.message }));
      const box = document.getElementById('templatePreviewBox');
      box.style.display = 'block';
      box.textContent = res.preview || res.error || JSON.stringify(res, null, 2);
    });
    document.getElementById('startTrainBtn').addEventListener('click', async () => {
      await api('/api/train/start', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          base_model: document.getElementById('trainBaseModel').value.trim(),
          dataset: document.getElementById('trainDatasetSelect').value,
          adapter_name: document.getElementById('trainAdapterName').value.trim() || ('lora_' + Date.now()),
          rank: parseInt(document.getElementById('trainRank').value) || 16,
          alpha: parseInt(document.getElementById('trainAlpha').value) || 32,
          epochs: parseInt(document.getElementById('trainEpochs').value) || 2,
          lr: parseFloat(document.getElementById('trainLr').value) || 2e-4,
          max_seq_len: parseInt(document.getElementById('trainSeqLen').value) || 1024,
          train_on_responses_only: document.getElementById('trainRespOnly').checked,
        }),
      }).then(() => { toast('QLoRA training started!', 'ok'); renderStudioLists(); }).catch(e => toast(e.message, 'err'));
    });
    document.getElementById('stopTrainBtn').addEventListener('click', async () => {
      const running = state.trainJobs.find(j => j.status === 'running');
      if (running) await api('/api/train/' + encodeURIComponent(running.id) + '/stop', { method: 'POST' }).then(() => { toast('Stopping & saving adapter', 'ok'); renderStudioLists(); });
    });

    // Eval & Benchmarks
    document.getElementById('runCompareBtn').addEventListener('click', async () => {
      const model = document.getElementById('cmpModelSelect').value;
      const lora = document.getElementById('cmpLoraSelect').value;
      const prompt = document.getElementById('cmpPrompt').value.trim();
      if (!model || !lora || !prompt) { toast('Pick model, LoRA, and enter a prompt', 'warn'); return; }
      toast('Running side-by-side comparison…');
      const res = await api('/api/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, lora, prompt }) }).catch(e => { toast(e.message, 'err'); return null; });
      if (!res) return;
      document.getElementById('compareResults').style.display = 'grid';
      document.getElementById('cmpBaseOut').textContent = res.base_output || '';
      document.getElementById('cmpLoraOut').textContent = res.lora_output || '';
      document.getElementById('cmpBaseMeta').textContent = `${(res.base_ms || 0)} ms`;
      document.getElementById('cmpLoraMeta').textContent = `${(res.lora_ms || 0)} ms`;
    });
    document.getElementById('runBenchBtn').addEventListener('click', async () => {
      const model = document.getElementById('benchModelSelect').value || state.activeModelId;
      if (!model) { toast('No model selected for benchmark', 'warn'); return; }
      toast('Benchmarking ' + model + '…');
      await api('/api/bench', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model }) })
        .then(() => { toast('Benchmark complete', 'ok'); refreshBenchmarks(); }).catch(e => toast(e.message, 'err'));
    });

    // Graph Memory
    document.getElementById('refreshGraphBtn').addEventListener('click', refreshGraphOverview);
    document.getElementById('compactGraphBtn').addEventListener('click', () => api('/api/graph/compact', { method: 'POST' }).then(() => { toast('DB compacted & deduplicated', 'ok'); refreshGraphOverview(); }));
    document.getElementById('graphSearchBtn').addEventListener('click', async () => {
      const q = document.getElementById('graphSearchInput').value.trim(); if (!q) return;
      const res = await api('/api/graph/query', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query: q, limit: 8 }) });
      document.getElementById('graphHitsList').innerHTML = (res.hits || []).map(h => `
        <div class="card" style="background:var(--surface-2);cursor:pointer;" data-open-gt="${esc(h.thread_id)}">
          <div style="display:flex;justify-content:space-between;"><strong>${esc(h.thread_title)}</strong><span class="badge accent">${esc(h.concept)}</span></div>
          <div class="card-sub" style="margin-top:4px;">${esc(h.snippet)}</div>
        </div>
      `).join('') || '<div class="card-sub">No matching graph nodes yet.</div>';
      document.querySelectorAll('[data-open-gt]').forEach(el => el.addEventListener('click', () => { selectThread(el.dataset.openGt); switchView('chat'); }));
    });

    // Settings
    document.querySelectorAll('.settings-tab').forEach(b => b.addEventListener('click', () => {
      document.querySelectorAll('.settings-tab').forEach(x => x.classList.remove('active'));
      document.querySelectorAll('.settings-pane').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      document.getElementById('pane-' + b.dataset.pane)?.classList.add('active');
      if (b.dataset.pane === 'diag') loadDiagnostics();
    }));
    const savedSkin = localStorage.getItem('kiln_skin') || 'ink';
    document.documentElement.setAttribute('data-skin', savedSkin);
    const skinSel = document.getElementById('skinSelect');
    if (skinSel) {
      skinSel.value = savedSkin;
      skinSel.addEventListener('change', e => {
        const sk = e.target.value;
        document.documentElement.setAttribute('data-skin', sk);
        localStorage.setItem('kiln_skin', sk);
        if (state.graphOverview) renderGraphCanvas();
        toast('Theme preset: ' + e.target.selectedOptions[0].textContent, 'ok');
      });
    }
    document.getElementById('replaySplashBtn').addEventListener('click', () => startOpeningSplash(true));
    document.getElementById('splashEnabledChk').addEventListener('change', e => localStorage.setItem('kiln_splash_enabled', e.target.checked ? 'true' : 'false'));
    document.getElementById('saveSettingsBtn').addEventListener('click', async () => {
      await api('/api/settings', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          compute_mode: document.getElementById('setBackend').value,
          gpu_layers: parseInt(document.getElementById('setGpuLayers').value),
          ctx_size: parseInt(document.getElementById('setCtx').value) || 4096,
          potato_mode: document.getElementById('ecoModeChk').checked,
        }),
      }).then(() => { toast('Settings saved', 'ok'); refreshStatus(); }).catch(e => toast(e.message, 'err'));
    });
    document.getElementById('copyDiagBtn').addEventListener('click', () => { navigator.clipboard?.writeText(document.getElementById('diagBox').textContent); toast('Diagnostics copied', 'ok'); });
    document.getElementById('saveInspBtn').addEventListener('click', () => { state.activeLora = document.getElementById('inspLoraSelect').value; updateLoraBadge(); saveCurrentThread(); toast('Thread settings applied', 'ok'); });
    document.getElementById('miniContinueBtn').addEventListener('click', () => window.ipc?.postMessage('mini:hide'));
    document.getElementById('miniSendBtn').addEventListener('click', async () => {
      const q = document.getElementById('miniInput').value.trim(); if (!q || !state.activeModelId) return;
      document.getElementById('miniBody').textContent = 'Thinking…';
      const r = await api('/v1/chat/completions', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: state.activeModelId, messages: [{ role: 'user', content: q }], stream: false }) }).catch(e => ({ error: e.message }));
      document.getElementById('miniBody').textContent = r?.choices?.[0]?.message?.content || r?.error || 'No response';
    });

    document.addEventListener('keydown', e => {
      if (e.ctrlKey && e.key.toLowerCase() === 'k') { e.preventDefault(); openModal('cmdModal'); document.getElementById('cmdSearchInput').focus(); }
      if (e.key === 'Escape') { closeSplashOverlay(); ['modelPickerModal', 'filesModal', 'cmdModal'].forEach(closeModal); }
    });

    wireGraphCanvasEvents();
    startOpeningSplash(false);
    refreshStatus();
    refreshThreads();
    renderMessages();

    // Wake-on-focus & low-resource adaptive polling (0 polling when hidden/unfocused)
    let pollTimer = null;
    function scheduleStatusPoll() {
      clearTimeout(pollTimer);
      if (document.hidden) return;
      const activeJobs = state.jobs.some(j => j.status === 'running' || j.status === 'queued')
        || state.trainJobs.some(j => j.status === 'running' || j.status === 'queued');
      const delay = activeJobs ? 2500 : (document.hasFocus() ? 20000 : 45000);
      pollTimer = setTimeout(async () => {
        if (!document.hidden) await refreshStatus();
        scheduleStatusPoll();
      }, delay);
    }
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) { refreshStatus(); scheduleStatusPoll(); }
      else clearTimeout(pollTimer);
    });
    window.addEventListener('focus', () => { refreshStatus(); scheduleStatusPoll(); });
    scheduleStatusPoll();
  });
})();
