/* ============================================================
   Ivan Admin Panel — admin.js
   Single-page application logic
   ============================================================ */

'use strict';

// ------------------------------------------------------------------ Config
const API = '/api/v1/admin';
const TOKEN_KEY = 'ivan_admin_access';
const REFRESH_KEY = 'ivan_admin_refresh';

// ------------------------------------------------------------------ State
let state = {
  user: null,
  docs: { items: [], total: 0, page: 1, pageSize: 20, search: '', category: '' },
  categories: [],
  chunks: { docId: null, docName: '', items: [], total: 0, page: 1, pageSize: 50 },
  convs: { items: [], total: 0, page: 1, pageSize: 20, search: '', activeId: null },
  activeConvDetail: null,
  activeProvMsgId: null,
  audit: { items: [], total: 0, page: 1, pageSize: 25, action: '' },
  deletePending: { type: null, id: null },
  editChunk: { id: null },
  selectedUploadFile: null,
  crawl: { activeJobId: null, pollTimer: null },
};


// ------------------------------------------------------------------ Helpers
const $ = (id) => document.getElementById(id);
const show = (el) => el?.classList.remove('hidden');
const hide = (el) => el?.classList.add('hidden');
const toggle = (el, force) => el?.classList.toggle('hidden', force !== undefined ? !force : undefined);

function toast(msg, type = 'info', ms = 3500) {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.className = `toast ${type}`;
  show(el);
  clearTimeout(el._timer);
  el._timer = setTimeout(() => hide(el), ms);
}

function fmtDate(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
}
function fmtNum(n) { return n != null ? Number(n).toLocaleString() : '—'; }

function escHtml(str) {
  if (!str) return '';
  return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function debounce(fn, ms) {
  let timer;
  return function (...args) { clearTimeout(timer); timer = setTimeout(() => fn.apply(this, args), ms); };
}

// ------------------------------------------------------------------ Auth/HTTP
function getToken() { return localStorage.getItem(TOKEN_KEY); }
function getRefresh() { return localStorage.getItem(REFRESH_KEY); }
function setTokens(a, r) { localStorage.setItem(TOKEN_KEY, a); localStorage.setItem(REFRESH_KEY, r); }
function clearTokens() { localStorage.removeItem(TOKEN_KEY); localStorage.removeItem(REFRESH_KEY); }

async function apiFetch(path, opts = {}) {
  const token = getToken();
  const headers = { ...(opts.headers || {}) };
  if (!(opts.body instanceof FormData) && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }
  if (token) headers['Authorization'] = `Bearer ${token}`;

  let res = await fetch(`${API}${path}`, { ...opts, headers });

  // Try token refresh on 401
  if (res.status === 401 && getRefresh()) {
    const refreshed = await tryRefresh();
    if (refreshed) {
      headers['Authorization'] = `Bearer ${getToken()}`;
      res = await fetch(`${API}${path}`, { ...opts, headers });
    }
  }
  return res;
}

async function tryRefresh() {
  const rt = getRefresh();
  if (!rt) return false;
  try {
    const res = await fetch(`${API}/auth/refresh`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ refresh_token: rt }),
    });
    if (!res.ok) { clearTokens(); showLogin(); return false; }
    const data = await res.json();
    setTokens(data.access_token, data.refresh_token);
    return true;
  } catch {
    clearTokens();
    showLogin();
    return false;
  }
}

async function apiJSON(path, opts = {}) {
  const res = await apiFetch(path, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    const msg = typeof err.detail === 'string' ? err.detail : (err.message || JSON.stringify(err));
    throw new Error(msg);
  }
  if (res.status === 204) return null;
  return res.json();
}

// ------------------------------------------------------------------ Navigation
function showLogin() { hide($('page-app')); show($('page-login')); $('page-login').classList.add('active'); }
function showApp() { hide($('page-login')); show($('page-app')); $('page-app').classList.remove('hidden'); }

function switchView(name) {
  document.querySelectorAll('.view').forEach(v => { v.classList.add('hidden'); v.classList.remove('active'); });
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  const view = document.getElementById(`view-${name}`);
  const nav = document.getElementById(`nav-${name}`);
  if (view) { view.classList.remove('hidden'); view.classList.add('active'); }
  if (nav) nav.classList.add('active');
  $('view-title').textContent = {
    dashboard: 'Dashboard',
    documents: 'Knowledge Base Documents',
    crawl: 'Web Crawler & Ingestion',
    conversations: 'Chat Conversations & Sessions',
    audit: 'Administrative Audit Logs',
    users: 'Admin User Management',
  }[name] ?? name;

  if (name === 'dashboard') loadStats();
  if (name === 'documents') { loadCategories(); loadDocs(); }
  if (name === 'crawl') checkActiveCrawlStatus();
  if (name === 'conversations') loadConversations();
  if (name === 'audit') loadAuditLogs();
  if (name === 'users') loadUsers();
}

// ------------------------------------------------------------------ Login & Logout
$('login-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = $('login-btn');
  const errEl = $('login-error');
  hide(errEl);
  btn.disabled = true;
  show($('login-spinner')); hide($('login-btn-text'));

  try {
    const res = await fetch(`${API}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        username: $('login-username').value.trim(),
        password: $('login-password').value,
      }),
    });
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      throw new Error(d.detail || 'Login failed');
    }
    const data = await res.json();
    setTokens(data.access_token, data.refresh_token);
    await loadMe();
    showApp();
    switchView('dashboard');
  } catch (err) {
    errEl.textContent = err.message;
    show(errEl);
  } finally {
    btn.disabled = false;
    hide($('login-spinner')); show($('login-btn-text'));
  }
});

$('toggle-pw').addEventListener('click', () => {
  const inp = $('login-password');
  inp.type = inp.type === 'password' ? 'text' : 'password';
});

$('logout-btn').addEventListener('click', async () => {
  await apiFetch('/auth/logout', { method: 'POST' }).catch(() => { });
  clearTokens();
  state.user = null;
  showLogin();
});

// ------------------------------------------------------------------ Current User Profile
async function loadMe() {
  const user = await apiJSON('/auth/me');
  state.user = user;
  $('sidebar-username').textContent = user.username;
  $('sidebar-role').textContent = user.role;
  $('sidebar-avatar').textContent = user.username[0].toUpperCase();

  // If viewer, disable create/edit action buttons
  const isViewer = user.role === 'viewer';
  if ($('open-add-kb-btn')) $('open-add-kb-btn').style.display = isViewer ? 'none' : '';
  if ($('open-create-user-btn')) $('open-create-user-btn').style.display = isViewer ? 'none' : '';
}

$('sidebar-toggle').addEventListener('click', () => {
  document.getElementById('sidebar').classList.toggle('collapsed');
});

document.querySelectorAll('.nav-item[data-view]').forEach(btn => {
  btn.addEventListener('click', () => switchView(btn.dataset.view));
});

// ------------------------------------------------------------------ Dashboard / Stats
async function loadStats() {
  try {
    const data = await apiJSON('/kb/stats');
    $('stat-docs-val').textContent = fmtNum(data.total_documents);
    $('stat-chunks-val').textContent = fmtNum(data.total_chunks);
    $('stat-convs-val').textContent = fmtNum(data.total_conversations);
    $('stat-msgs-val').textContent = fmtNum(data.total_messages);
    document.querySelectorAll('.stat-card').forEach(c => c.classList.remove('loading-shimmer'));

    const tbody = $('kb-tbody');
    tbody.innerHTML = data.knowledge_bases.length
      ? data.knowledge_bases.map(kb =>
        `<tr><td><strong>${escHtml(kb.name)}</strong></td><td>${fmtNum(kb.documents)}</td></tr>`
      ).join('')
      : `<tr><td colspan="2" class="empty-row">No knowledge bases found</td></tr>`;
  } catch (err) {
    toast('Failed to load stats: ' + err.message, 'error');
  }
}
$('refresh-stats-btn').addEventListener('click', loadStats);

// ------------------------------------------------------------------ Categories
async function loadCategories() {
  try {
    const cats = await apiJSON('/kb/categories');
    state.categories = cats;

    // Filter dropdown in documents view
    const filterSelect = $('doc-category-filter');
    const curVal = filterSelect.value;
    filterSelect.innerHTML = '<option value="">All Categories</option>' +
      cats.map(c => `<option value="${escHtml(c)}">${escHtml(c)}</option>`).join('');
    filterSelect.value = curVal;

    // Datalists for modals
    const datalistHtml = cats.map(c => `<option value="${escHtml(c)}">`).join('');
    if ($('kb-cat-datalist')) $('kb-cat-datalist').innerHTML = datalistHtml;
    if ($('kb-cat-datalist-upload')) $('kb-cat-datalist-upload').innerHTML = datalistHtml;
  } catch (err) {
    console.warn('Failed to load categories:', err);
  }
}

// ------------------------------------------------------------------ Documents List
async function loadDocs() {
  const tbody = $('docs-tbody');
  tbody.innerHTML = `<tr><td colspan="7" class="empty-row">Loading…</td></tr>`;
  try {
    const qs = new URLSearchParams({
      page: state.docs.page,
      page_size: state.docs.pageSize,
    });
    if (state.docs.category) qs.set('knowledge_base', state.docs.category);
    if (state.docs.search) qs.set('search', state.docs.search);

    const data = await apiJSON(`/kb/documents?${qs}`);
    state.docs.items = data.items;
    state.docs.total = data.total;
    renderDocs();
    renderDocPagination();
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-row">Error: ${escHtml(err.message)}</td></tr>`;
  }
}

function renderDocs() {
  const tbody = $('docs-tbody');
  if (!state.docs.items.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-row">No documents found matching criteria</td></tr>`;
    return;
  }
  const isViewer = state.user?.role === 'viewer';
  tbody.innerHTML = state.docs.items.map(doc => `
    <tr>
      <td><strong>${escHtml(doc.name)}</strong></td>
      <td><code>${escHtml(doc.knowledge_base)}</code></td>
      <td>${escHtml(doc.source_type)}</td>
      <td><span class="role-badge">${fmtNum(doc.chunk_count)} chunks</span></td>
      <td>v${doc.version}</td>
      <td>${fmtDate(doc.updated_at)}</td>
      <td>
        <div style="display:flex;gap:6px;">
          <button class="btn btn-ghost btn-sm" onclick="openChunks('${doc.id}', '${escHtml(doc.name)}')">Chunks</button>
          ${!isViewer ? `
            <button class="btn btn-ghost btn-sm" id="reindex-btn-${doc.id}" title="Re-chunk and refresh embeddings" onclick="reindexDoc('${doc.id}', '${escHtml(doc.name)}')">&#8635; Sync</button>
            <button class="btn btn-danger btn-sm" onclick="confirmDeleteDoc('${doc.id}', '${escHtml(doc.name)}')">Delete</button>
          ` : ''}
        </div>
      </td>
    </tr>
  `).join('');
}

function renderDocPagination() {
  const pag = $('docs-pagination');
  const totalPages = Math.max(1, Math.ceil(state.docs.total / state.docs.pageSize));
  if (totalPages <= 1) { pag.innerHTML = ''; return; }
  let html = '';
  for (let i = 1; i <= totalPages; i++) {
    html += `<button class="page-btn${i === state.docs.page ? ' active' : ''}" onclick="goDocPage(${i})">${i}</button>`;
  }
  pag.innerHTML = html;
}

window.goDocPage = (p) => { state.docs.page = p; loadDocs(); };

$('doc-search').addEventListener('input', debounce((e) => {
  state.docs.search = e.target.value.trim();
  state.docs.page = 1;
  loadDocs();
}, 350));

$('doc-category-filter').addEventListener('change', (e) => {
  state.docs.category = e.target.value;
  state.docs.page = 1;
  loadDocs();
});

$('doc-refresh-btn').addEventListener('click', loadDocs);

// ------------------------------------------------------------------ Re-index Document
window.reindexDoc = async (id, name) => {
  const btn = document.getElementById(`reindex-btn-${id}`);
  if (btn) { btn.disabled = true; btn.textContent = 'Syncing…'; }
  try {
    const res = await apiJSON(`/kb/documents/${id}/reindex`, { method: 'POST' });
    toast(`Synced "${name}": ${res.chunks_reindexed} chunks updated`, 'success');
    await loadDocs();
    await loadStats();
  } catch (err) {
    toast(`Sync failed: ${err.message}`, 'error');
  } finally {
    if (btn) { btn.disabled = false; btn.innerHTML = '&#8635; Sync'; }
  }
};

// ------------------------------------------------------------------ Delete Document
window.confirmDeleteDoc = (id, name) => {
  state.deletePending = { type: 'doc', id };
  $('modal-delete-doc-msg').textContent = `Are you sure you want to delete "${name}" and all associated vectors? Chatbot retrieval will immediately cease using this document.`;
  show($('modal-delete-doc'));
};
$('modal-delete-doc-cancel').addEventListener('click', () => hide($('modal-delete-doc')));
$('modal-delete-doc-confirm').addEventListener('click', async () => {
  hide($('modal-delete-doc'));
  try {
    await apiJSON(`/kb/documents/${state.deletePending.id}`, { method: 'DELETE' });
    toast('Document and chunks removed successfully', 'success');
    await loadDocs();
    await loadStats();
  } catch (err) {
    toast('Delete failed: ' + err.message, 'error');
  }
});

// ------------------------------------------------------------------ Add Knowledge Modal (Manual & Upload)
$('open-add-kb-btn').addEventListener('click', () => {
  $('manual-kb-form').reset();
  $('upload-kb-form').reset();
  state.selectedUploadFile = null;
  hide($('upload-file-info'));
  show($('upload-dropzone'));
  hide($('manual-kb-error'));
  hide($('upload-kb-error'));
  show($('modal-add-kb'));
  switchAddKbTab('manual');
});

document.querySelectorAll('.cancel-add-kb').forEach(btn => {
  btn.addEventListener('click', () => hide($('modal-add-kb')));
});
$('add-kb-close').addEventListener('click', () => hide($('modal-add-kb')));

function switchAddKbTab(tab) {
  if (tab === 'manual') {
    $('tab-btn-manual').classList.add('active');
    $('tab-btn-upload').classList.remove('active');
    show($('manual-kb-form'));
    hide($('upload-kb-form'));
  } else {
    $('tab-btn-upload').classList.add('active');
    $('tab-btn-manual').classList.remove('active');
    show($('upload-kb-form'));
    hide($('manual-kb-form'));
  }
}
$('tab-btn-manual').addEventListener('click', () => switchAddKbTab('manual'));
$('tab-btn-upload').addEventListener('click', () => switchAddKbTab('upload'));

// Manual Document Creation Submit
$('manual-kb-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = $('manual-kb-submit-btn');
  const errEl = $('manual-kb-error');
  hide(errEl);
  btn.disabled = true;
  show($('manual-kb-spinner')); hide($('manual-kb-btn-text'));

  const name = $('manual-kb-name').value.trim();
  const category = $('manual-kb-cat').value.trim() || 'General';
  const content = $('manual-kb-content').value.trim();

  try {
    const res = await apiJSON('/kb/documents', {
      method: 'POST',
      body: JSON.stringify({ name, knowledge_base: category, content, scope_type: 'global' }),
    });
    hide($('modal-add-kb'));
    toast(`Created and ingested "${res.name}" (${res.chunk_count} chunks)`, 'success');
    await loadDocs();
    await loadStats();
  } catch (err) {
    errEl.textContent = err.message;
    show(errEl);
  } finally {
    btn.disabled = false;
    hide($('manual-kb-spinner')); show($('manual-kb-btn-text'));
  }
});

// File Upload Dropzone
const dropzone = $('upload-dropzone');
const fileInput = $('upload-file-input');

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleSelectedFile(e.dataTransfer.files[0]);
  }
});
fileInput.addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) {
    handleSelectedFile(e.target.files[0]);
  }
});

function handleSelectedFile(file) {
  state.selectedUploadFile = file;
  $('upload-file-name').textContent = `${file.name} (${Math.round(file.size / 1024)} KB)`;
  show($('upload-file-info'));
  hide($('upload-dropzone'));
}

$('upload-file-remove').addEventListener('click', () => {
  state.selectedUploadFile = null;
  fileInput.value = '';
  hide($('upload-file-info'));
  show($('upload-dropzone'));
});

$('upload-kb-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const errEl = $('upload-kb-error');
  const btn = $('upload-kb-submit-btn');
  hide(errEl);

  if (!state.selectedUploadFile) {
    errEl.textContent = 'Please choose a file to upload (.md, .txt, or .pdf).';
    show(errEl);
    return;
  }

  btn.disabled = true;
  show($('upload-kb-spinner')); hide($('upload-kb-btn-text'));

  const formData = new FormData();
  formData.append('file', state.selectedUploadFile);
  formData.append('knowledge_base', $('upload-kb-cat').value.trim() || 'General');
  formData.append('scope_type', 'global');

  try {
    const res = await apiJSON('/kb/upload', {
      method: 'POST',
      body: formData,
    });
    hide($('modal-add-kb'));
    toast(`Uploaded and indexed "${res.name}" (${res.chunk_count} chunks)`, 'success');
    await loadDocs();
    await loadStats();
  } catch (err) {
    errEl.textContent = err.message;
    show(errEl);
  } finally {
    btn.disabled = false;
    hide($('upload-kb-spinner')); show($('upload-kb-btn-text'));
  }
});

// ------------------------------------------------------------------ Chunks panel
window.openChunks = async (docId, docName) => {
  state.chunks = { docId, docName, items: [], total: 0, page: 1, pageSize: 50 };
  $('chunks-panel-title').textContent = docName;
  $('chunks-panel-sub').textContent = '';
  $('chunks-list').innerHTML = '<p class="muted" style="padding:16px">Loading chunks…</p>';
  show($('chunks-panel'));
  await loadChunks();
};

$('chunks-close-btn').addEventListener('click', () => hide($('chunks-panel')));

async function loadChunks() {
  const { docId, page, pageSize } = state.chunks;
  try {
    const qs = new URLSearchParams({ page, page_size: pageSize });
    const data = await apiJSON(`/kb/documents/${docId}/chunks?${qs}`);
    state.chunks.items = data.items;
    state.chunks.total = data.total;
    $('chunks-panel-sub').textContent = `${fmtNum(data.total)} chunks indexed in vector store`;
    renderChunks();
    renderChunkPagination();
  } catch (err) {
    $('chunks-list').innerHTML = `<p style="color:var(--danger);padding:16px">Error: ${escHtml(err.message)}</p>`;
  }
}

function renderChunks() {
  const list = $('chunks-list');
  if (!state.chunks.items.length) {
    list.innerHTML = '<p class="muted" style="padding:16px">No chunks found.</p>';
    return;
  }
  const isViewer = state.user?.role === 'viewer';
  list.innerHTML = state.chunks.items.map(c => `
    <div class="chunk-card">
      <div class="chunk-header">
        <span class="chunk-index">#${c.chunk_index}</span>
        ${!isViewer ? `
          <div class="chunk-actions">
            <button class="btn btn-ghost btn-sm" onclick="openEditChunk('${c.id}', ${c.chunk_index})">Edit</button>
            <button class="btn btn-danger btn-sm" onclick="deleteChunk('${c.id}')">Del</button>
          </div>
        ` : ''}
      </div>
      ${c.heading_path ? `<div class="chunk-meta"><span>&#128204; ${escHtml(c.heading_path)}</span></div>` : ''}
      <div class="chunk-content">${escHtml(c.content)}</div>
      <div class="chunk-meta">
        <span>${c.content_type}</span>
        <span>${c.token_count} tokens</span>
        <span>${fmtDate(c.created_at)}</span>
      </div>
    </div>
  `).join('');
}

function renderChunkPagination() {
  const pag = $('chunks-pagination');
  const totalPages = Math.max(1, Math.ceil(state.chunks.total / state.chunks.pageSize));
  if (totalPages <= 1) { pag.innerHTML = ''; return; }
  let html = '';
  for (let i = 1; i <= totalPages; i++) {
    html += `<button class="page-btn${i === state.chunks.page ? ' active' : ''}" onclick="goChunkPage(${i})">${i}</button>`;
  }
  pag.innerHTML = html;
}

window.goChunkPage = (p) => { state.chunks.page = p; loadChunks(); };

window.openEditChunk = (id) => {
  const chunk = state.chunks.items.find(c => c.id === id);
  if (!chunk) return;
  state.editChunk = { id };
  $('edit-chunk-meta').textContent = `Chunk #${chunk.chunk_index} — ${chunk.token_count} tokens`;
  $('edit-chunk-content').value = chunk.content;
  hide($('edit-chunk-error'));
  show($('modal-edit-chunk'));
};
$('edit-chunk-cancel').addEventListener('click', () => hide($('modal-edit-chunk')));
$('edit-chunk-save').addEventListener('click', async () => {
  const content = $('edit-chunk-content').value.trim();
  if (!content) return;
  hide($('edit-chunk-error'));
  try {
    await apiJSON(`/kb/chunks/${state.editChunk.id}`, {
      method: 'PUT',
      body: JSON.stringify({ content }),
    });
    hide($('modal-edit-chunk'));
    toast('Chunk updated. Click "Sync" on document row to update vector embeddings.', 'success', 5000);
    await loadChunks();
  } catch (err) {
    const errEl = $('edit-chunk-error');
    errEl.textContent = err.message;
    show(errEl);
  }
});

window.deleteChunk = async (id) => {
  if (!confirm('Delete this chunk from the vector database?')) return;
  try {
    await apiJSON(`/kb/chunks/${id}`, { method: 'DELETE' });
    toast('Chunk deleted', 'success');
    await loadChunks();
    await loadStats();
  } catch (err) {
    toast('Delete failed: ' + err.message, 'error');
  }
};

// ------------------------------------------------------------------ Web Crawl
$('crawl-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = $('crawl-btn');
  const errEl = $('crawl-error');
  const resultEl = $('crawl-result');
  const progressEl = $('crawl-progress');

  hide(errEl);
  hide(resultEl);
  btn.disabled = true;
  show($('crawl-spinner'));
  hide($('crawl-btn-text'));

  const rawUrls = $('crawl-urls').value.trim();
  const urls = rawUrls ? rawUrls.split('\n').map(u => u.trim()).filter(Boolean) : undefined;
  const maxPages = parseInt($('crawl-pages').value, 10) || 20;

  const payload = {
    ...(urls ? { urls } : {}),
    max_depth: parseInt($('crawl-depth').value, 10) || 1,
    max_pages: maxPages,
    request_delay: parseFloat($('crawl-delay').value) || 0.3,
    target_filename: $('crawl-filename').value.trim() || 'Website.md',
    auto_ingest: $('crawl-auto-ingest').checked,
    append_mode: $('crawl-append').checked,
  };

  // Reset & show live progress card
  $('crawl-stat-scraped').textContent = '0';
  $('crawl-stat-left').textContent = String(maxPages);
  $('crawl-stat-queue').textContent = String(urls ? urls.length : 3);
  $('crawl-stat-discovered').textContent = String(urls ? urls.length : 3);
  $('crawl-progress-bar').style.width = '0%';
  $('crawl-current-url').textContent = 'Initializing crawler workers…';
  $('crawl-progress-status-text').textContent = 'Crawl job queued…';
  show($('crawl-progress-spinner'));
  const badge = $('crawl-progress-badge');
  badge.textContent = 'RUNNING';
  badge.style.background = 'rgba(108,99,255,0.2)';
  badge.style.color = '#a5b4fc';
  badge.style.borderColor = 'rgba(108,99,255,0.4)';
  show(progressEl);

  try {
    const data = await apiJSON('/kb/crawl', { method: 'POST', body: JSON.stringify(payload) });
    if (data.job_id) {
      state.crawl.activeJobId = data.job_id;
      startCrawlPolling(data.job_id);
      toast('Web crawl started in background.', 'info');
    } else {
      // Direct synchronous response fallback
      renderCrawlResult(data);
      show(resultEl);
      hide(progressEl);
      btn.disabled = false;
      hide($('crawl-spinner'));
      show($('crawl-btn-text'));
      toast('Crawl complete!', 'success');
      if (data.ingested) { loadStats(); loadDocs(); }
    }
  } catch (err) {
    errEl.textContent = err.message;
    show(errEl);
    hide(progressEl);
    btn.disabled = false;
    hide($('crawl-spinner'));
    show($('crawl-btn-text'));
  }
});

function startCrawlPolling(jobId) {
  stopCrawlPolling();
  state.crawl.activeJobId = jobId;

  async function poll() {
    try {
      const status = await apiJSON(`/kb/crawl/status?job_id=${encodeURIComponent(jobId)}`);
      if (!status || status.status === 'idle') {
        stopCrawlPolling();
        return;
      }

      // Live metrics update
      $('crawl-stat-scraped').textContent = fmtNum(status.pages_scraped ?? 0);
      $('crawl-stat-left').textContent = fmtNum(status.pages_left_to_fetch ?? 0);
      $('crawl-stat-queue').textContent = fmtNum(status.queue_remaining ?? 0);
      $('crawl-stat-discovered').textContent = fmtNum(status.total_discovered ?? 0);
      $('crawl-progress-bar').style.width = `${Math.max(0, Math.min(100, status.progress_pct ?? 0))}%`;

      if (status.current_url) {
        $('crawl-current-url').textContent = status.current_url;
        $('crawl-current-url').title = status.current_url;
      }

      if (status.status === 'running') {
        const scraped = status.pages_scraped ?? 0;
        const maxPages = status.max_pages ?? 20;
        const left = status.pages_left_to_fetch ?? Math.max(0, maxPages - scraped);
        $('crawl-progress-status-text').textContent =
          `Scraping & ingesting (${scraped}/${maxPages} scraped, ${left} pages left to fetch)…`;
      } else if (status.status === 'completed') {
        stopCrawlPolling();
        $('crawl-progress-bar').style.width = '100%';
        $('crawl-progress-status-text').textContent = 'Crawl and ingestion completed successfully.';
        hide($('crawl-progress-spinner'));
        const badge = $('crawl-progress-badge');
        badge.textContent = 'COMPLETED';
        badge.style.background = 'rgba(34,197,94,0.2)';
        badge.style.color = '#86efac';
        badge.style.borderColor = 'rgba(34,197,94,0.4)';

        const resultData = status.result || status;
        renderCrawlResult(resultData);
        show($('crawl-result'));
        toast('Web crawl & knowledge ingestion complete!', 'success');

        const btn = $('crawl-btn');
        btn.disabled = false;
        hide($('crawl-spinner'));
        show($('crawl-btn-text'));

        if (resultData.ingested) {
          loadStats();
          loadDocs();
        }
      } else if (status.status === 'failed') {
        stopCrawlPolling();
        hide($('crawl-progress-spinner'));
        const badge = $('crawl-progress-badge');
        badge.textContent = 'FAILED';
        badge.style.background = 'rgba(239,68,68,0.2)';
        badge.style.color = '#fca5a5';
        badge.style.borderColor = 'rgba(239,68,68,0.4)';
        $('crawl-progress-status-text').textContent = 'Crawl execution failed.';

        const errEl = $('crawl-error');
        errEl.textContent = status.error || 'Crawl failed with an unknown error.';
        show(errEl);

        const btn = $('crawl-btn');
        btn.disabled = false;
        hide($('crawl-spinner'));
        show($('crawl-btn-text'));
      }
    } catch (err) {
      console.warn('Crawl status poll error:', err);
    }
  }

  // Poll immediately once, then repeat every 1.2s
  poll();
  state.crawl.pollTimer = setInterval(poll, 1200);
}

function stopCrawlPolling() {
  if (state.crawl.pollTimer) {
    clearInterval(state.crawl.pollTimer);
    state.crawl.pollTimer = null;
  }
}

async function checkActiveCrawlStatus() {
  try {
    const status = await apiJSON('/kb/crawl/status');
    if (status && status.status === 'running') {
      const btn = $('crawl-btn');
      btn.disabled = true;
      show($('crawl-spinner'));
      hide($('crawl-btn-text'));
      show($('crawl-progress'));
      startCrawlPolling(status.job_id);
    }
  } catch (err) {
    console.warn('Error checking active crawl status:', err);
  }
}

function renderCrawlResult(data) {
  const pagesRemaining = data.pages_remaining !== undefined ? data.pages_remaining : 0;
  const totalDiscovered = data.total_discovered || data.pages_scraped;
  $('crawl-result-body').innerHTML = `
    <div class="result-kv">
      <span class="k">Status</span>             <span class="v">${data.success ? '✅ Success' : '❌ Failed'}</span>
      <span class="k">Target File</span>        <span class="v"><code>${escHtml(data.target_file)}</code></span>
      <span class="k">Pages Scraped</span>      <span class="v"><strong>${data.pages_scraped}</strong></span>
      <span class="k">Pages Left to Fetch</span> <span class="v"><strong>${pagesRemaining}</strong> (Total Discovered on Site: ${totalDiscovered})</span>
      <span class="k">Pages Failed</span>       <span class="v">${data.pages_failed}</span>
      <span class="k">Total Characters</span>   <span class="v">${fmtNum(data.total_characters)}</span>
      <span class="k">Vector Ingested</span>    <span class="v">${data.ingested ? '✅ Yes' : '❌ No'}</span>
      <span class="k">Chunks Stored</span>      <span class="v">${fmtNum(data.chunks_ingested)}</span>
      <span class="k">Report Details</span>     <span class="v">${escHtml(data.message)}</span>
    </div>
  `;
}

// ------------------------------------------------------------------ Audit Logs
async function loadAuditLogs() {
  const tbody = $('audit-tbody');
  tbody.innerHTML = `<tr><td colspan="6" class="empty-row">Loading audit logs…</td></tr>`;
  try {
    const qs = new URLSearchParams({
      page: state.audit.page,
      page_size: state.audit.pageSize,
    });
    if (state.audit.action) qs.set('action', state.audit.action);

    const data = await apiJSON(`/audit-logs?${qs}`);
    state.audit.items = data.items;
    state.audit.total = data.total;
    renderAuditLogs();
    renderAuditPagination();
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-row">Error: ${escHtml(err.message)}</td></tr>`;
  }
}

function renderAuditLogs() {
  const tbody = $('audit-tbody');
  if (!state.audit.items.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-row">No audit logs recorded</td></tr>`;
    return;
  }

  tbody.innerHTML = state.audit.items.map(log => {
    let badgeClass = 'badge-update';
    if (log.action.includes('create') || log.action.includes('upload')) badgeClass = 'badge-create';
    else if (log.action.includes('delete')) badgeClass = 'badge-delete';
    else if (log.action.includes('reindex')) badgeClass = 'badge-reindex';
    else if (log.action.includes('login')) badgeClass = 'badge-login';
    else if (log.action.includes('crawl')) badgeClass = 'badge-crawl';

    const detailsStr = log.details ? escHtml(JSON.stringify(log.details)) : '—';
    return `
      <tr>
        <td style="white-space:nowrap">${fmtDate(log.created_at)}</td>
        <td><strong>${escHtml(log.username)}</strong></td>
        <td><span class="audit-badge ${badgeClass}">${escHtml(log.action)}</span></td>
        <td><code>${escHtml(log.target_type)}:${escHtml(log.target_id || '—')}</code></td>
        <td style="font-size:12px;color:var(--text-dim);max-width:260px;overflow:hidden;text-overflow:ellipsis;">${detailsStr}</td>
        <td>${escHtml(log.ip_address || '—')}</td>
      </tr>
    `;
  }).join('');
}

function renderAuditPagination() {
  const pag = $('audit-pagination');
  const totalPages = Math.max(1, Math.ceil(state.audit.total / state.audit.pageSize));
  if (totalPages <= 1) { pag.innerHTML = ''; return; }
  let html = '';
  for (let i = 1; i <= totalPages; i++) {
    html += `<button class="page-btn${i === state.audit.page ? ' active' : ''}" onclick="goAuditPage(${i})">${i}</button>`;
  }
  pag.innerHTML = html;
}

window.goAuditPage = (p) => { state.audit.page = p; loadAuditLogs(); };

$('audit-action-filter').addEventListener('change', (e) => {
  state.audit.action = e.target.value;
  state.audit.page = 1;
  loadAuditLogs();
});

$('audit-refresh-btn').addEventListener('click', loadAuditLogs);

// ------------------------------------------------------------------ Admin Users
async function loadUsers() {
  const tbody = $('users-tbody');
  tbody.innerHTML = `<tr><td colspan="6" class="empty-row">Loading…</td></tr>`;
  try {
    const users = await apiJSON('/users');
    if (!users.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-row">No admin users found</td></tr>`;
      return;
    }
    tbody.innerHTML = users.map(u => `
      <tr>
        <td><strong>${escHtml(u.username)}</strong></td>
        <td>${escHtml(u.email)}</td>
        <td><span class="role-badge">${escHtml(u.role)}</span></td>
        <td>${u.is_active ? '<span style="color:var(--success)">Active</span>' : '<span style="color:var(--danger)">Disabled</span>'}</td>
        <td>${fmtDate(u.created_at)}</td>
        <td>
          ${u.id !== state.user?.id
        ? `<button class="btn btn-danger btn-sm" onclick="deleteAdminUser('${u.id}', '${escHtml(u.username)}')">Delete</button>`
        : '<span class="muted" style="font-size:11px">Current User</span>'}
        </td>
      </tr>
    `).join('');
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-row">Error: ${escHtml(err.message)}</td></tr>`;
  }
}

$('open-create-user-btn').addEventListener('click', () => {
  $('create-user-form').reset();
  hide($('create-user-error'));
  show($('modal-create-user'));
});
$('create-user-cancel').addEventListener('click', () => hide($('modal-create-user')));
$('create-user-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const errEl = $('create-user-error');
  hide(errEl);
  try {
    await apiJSON('/users', {
      method: 'POST',
      body: JSON.stringify({
        username: $('new-username').value.trim(),
        email: $('new-email').value.trim(),
        password: $('new-password').value,
        role: $('new-role').value,
      }),
    });
    hide($('modal-create-user'));
    toast('Admin user created', 'success');
    loadUsers();
  } catch (err) {
    errEl.textContent = err.message;
    show(errEl);
  }
});

window.deleteAdminUser = async (id, username) => {
  if (!confirm(`Delete admin user "${username}"?`)) return;
  try {
    await apiJSON(`/users/${id}`, { method: 'DELETE' });
    toast(`User "${username}" deleted`, 'success');
    loadUsers();
  } catch (err) {
    toast('Failed: ' + err.message, 'error');
  }
};

// Change password
$('change-pw-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const errEl = $('pw-error');
  const succEl = $('pw-success');
  hide(errEl); hide(succEl);
  try {
    await apiJSON('/users/change-password', {
      method: 'POST',
      body: JSON.stringify({
        current_password: $('cur-pw').value,
        new_password: $('new-pw').value,
      }),
    });
    $('change-pw-form').reset();
    show(succEl);
    toast('Password changed', 'success');
  } catch (err) {
    errEl.textContent = err.message;
    show(errEl);
  }
});

// ------------------------------------------------------------------ Conversations & Sessions
function formatRelativeTime(iso) {
  if (!iso) return '—';
  const diff = Date.now() - new Date(iso).getTime();
  const mins = Math.floor(diff / 60000);
  if (mins < 1) return 'just now';
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  if (days < 7) return `${days}d ago`;
  return fmtDate(iso);
}

function formatTime(iso) {
  if (!iso) return '';
  return new Date(iso).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function formatMessageText(text) {
  if (!text) return '';
  let safe = escHtml(text);
  safe = safe.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  safe = safe.replace(/\*(.*?)\*/g, '<em>$1</em>');
  safe = safe.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
  return safe;
}

async function loadConversations() {
  const container = $('conv-list');
  container.innerHTML = `<div class="empty-row">Loading sessions…</div>`;
  try {
    const params = new URLSearchParams({
      page: state.convs.page,
      page_size: state.convs.pageSize,
    });
    if (state.convs.search) params.set('search', state.convs.search);

    const data = await apiJSON(`/conversations?${params}`);
    state.convs.items = data.items;
    state.convs.total = data.total;
    $('conv-total-badge').textContent = `${fmtNum(data.total)} Sessions`;

    if (!data.items.length) {
      container.innerHTML = `<div class="empty-row">No conversation sessions found</div>`;
      renderConvPagination(data.total_pages);
      return;
    }

    container.innerHTML = data.items.map(conv => {
      const isActive = conv.id === state.convs.activeId ? ' active' : '';
      const leadTag = conv.contact_id ? `<span class="badge badge-lead">Lead: ${escHtml(conv.contact_id.slice(0, 10))}…</span>` : '';
      const stateTag = conv.current_state ? `<span class="badge">${escHtml(conv.current_state)}</span>` : '';
      const countTag = `<span class="badge badge-count">${conv.message_count} msgs</span>`;
      const timeStr = formatRelativeTime(conv.updated_at);
      const previewText = conv.latest_message ? escHtml(conv.latest_message) : '<em>No messages yet</em>';

      return `
        <div class="conv-card${isActive}" data-id="${conv.id}">
          <div class="conv-card-top">
            <span class="conv-card-id" title="${escHtml(conv.session_id)}">${escHtml(conv.session_id.slice(0, 16))}…</span>
            <span class="conv-card-time">${timeStr}</span>
          </div>
          <div class="conv-card-badges">
            ${leadTag}
            ${stateTag}
            ${countTag}
          </div>
          <div class="conv-card-preview">${previewText}</div>
        </div>
      `;
    }).join('');

    container.querySelectorAll('.conv-card').forEach(card => {
      card.addEventListener('click', () => {
        selectConversation(card.dataset.id);
      });
    });

    renderConvPagination(data.total_pages);

    if (state.convs.activeId) {
      const activeEl = container.querySelector(`.conv-card[data-id="${state.convs.activeId}"]`);
      if (activeEl) activeEl.classList.add('active');
    }
  } catch (err) {
    container.innerHTML = `<div class="error-msg">Failed to load conversations: ${escHtml(err.message)}</div>`;
  }
}

function renderConvPagination(totalPages) {
  const pag = $('conv-pagination');
  if (totalPages <= 1) { pag.innerHTML = ''; return; }
  let html = '';
  for (let i = 1; i <= totalPages; i++) {
    html += `<button class="page-btn${i === state.convs.page ? ' active' : ''}" onclick="goConvPage(${i})">${i}</button>`;
  }
  pag.innerHTML = html;
}

window.goConvPage = (p) => {
  state.convs.page = p;
  loadConversations();
};

async function selectConversation(convId) {
  state.convs.activeId = convId;
  document.querySelectorAll('.conv-card').forEach(c => {
    c.classList.toggle('active', c.dataset.id === convId);
  });

  const emptyEl = $('conv-transcript-empty');
  const contentEl = $('conv-transcript-content');
  const streamEl = $('conv-messages-stream');

  hide(emptyEl);
  show(contentEl);
  streamEl.innerHTML = `<div class="empty-row">Loading transcript…</div>`;

  try {
    const conv = await apiJSON(`/conversations/${convId}`);
    state.activeConvDetail = conv;

    $('conv-detail-session-id').textContent = conv.session_id;
    $('conv-detail-session-id').title = conv.session_id;
    $('conv-detail-state').textContent = conv.current_state || 'IDLE';

    if (conv.contact_id) {
      $('conv-detail-contact').textContent = `Lead: ${conv.contact_id}`;
      show($('conv-detail-contact'));
    } else {
      hide($('conv-detail-contact'));
    }

    $('conv-detail-created').textContent = `Started: ${fmtDate(conv.created_at)}`;
    $('conv-detail-count').textContent = `${conv.messages.length} messages`;

    if (conv.current_topic) {
      $('conv-topic-text').textContent = conv.current_topic;
      show($('conv-detail-topic'));
    } else {
      hide($('conv-detail-topic'));
    }

    if (conv.summary) {
      $('conv-summary-text').textContent = conv.summary;
      show($('conv-summary-box'));
    } else {
      hide($('conv-summary-box'));
    }

    if (!conv.messages.length) {
      streamEl.innerHTML = `<div class="empty-row">No messages recorded in this session.</div>`;
      return;
    }

    streamEl.innerHTML = conv.messages.map(msg => {
      const isUser = msg.role === 'user';
      const roleClass = isUser ? 'user-row' : 'assistant-row';
      const bubbleClass = isUser ? 'user-bubble' : 'bot-bubble';
      const avatarClass = isUser ? 'user-avatar' : 'bot-avatar';
      const avatarIcon = isUser ? '👤' : '◆';
      const timeStr = formatTime(msg.created_at);

      if (isUser) {
        return `
          <div class="chat-row ${roleClass}">
            <div class="chat-bubble ${bubbleClass}">
              <div class="chat-text">${formatMessageText(msg.content)}</div>
              <span class="chat-time">${timeStr}</span>
            </div>
            <div class="chat-avatar ${avatarClass}" title="User">${avatarIcon}</div>
          </div>
        `;
      }

      // Assistant response: check evaluation and provenance chunks
      const evalItem = msg.evaluations && msg.evaluations.length ? msg.evaluations[0] : null;
      const isHelpful = evalItem?.is_helpful === true;
      const isUnhelpful = evalItem?.is_helpful === false;
      const helpfulClass = isHelpful ? ' active-helpful' : '';
      const unhelpfulClass = isUnhelpful ? ' active-unhelpful' : '';

      const chunks = msg.msg_metadata?.retrieved_chunks || [];
      const chunkCount = chunks.length;

      return `
        <div class="chat-row ${roleClass}">
          <div class="chat-avatar ${avatarClass}" title="Ivan Assistant">${avatarIcon}</div>
          <div class="chat-bubble ${bubbleClass}">
            <div class="chat-text">${formatMessageText(msg.content)}</div>
            <div class="bot-bubble-footer">
              <span class="chat-time">${timeStr}</span>
              <div class="bot-bubble-actions">
                <button class="msg-btn${helpfulClass}" id="btn-helpful-${msg.id}" title="Mark as helpful & accurate" onclick="quickRateMessage('${msg.id}', true)">👍</button>
                <button class="msg-btn${unhelpfulClass}" id="btn-unhelpful-${msg.id}" title="Dislike / Inaccurate & inspect sources" onclick="openProvenanceDrawer('${msg.id}')">👎</button>
                ${chunkCount > 0 ? `<button class="msg-btn prov-btn" title="Inspect ${chunkCount} retrieved knowledge sources" onclick="openProvenanceDrawer('${msg.id}')">🔍 ${chunkCount} Sources</button>` : ''}
              </div>
            </div>
          </div>
        </div>
      `;
    }).join('');


    streamEl.scrollTop = streamEl.scrollHeight;

  } catch (err) {
    streamEl.innerHTML = `<div class="error-msg">Failed to load transcript: ${escHtml(err.message)}</div>`;
  }
}

function copyTranscript() {
  const conv = state.activeConvDetail;
  if (!conv || !conv.messages || !conv.messages.length) {
    toast('No messages to copy', 'error');
    return;
  }
  let transcript = `Session ID: ${conv.session_id}\n`;
  if (conv.contact_id) transcript += `Contact ID: ${conv.contact_id}\n`;
  transcript += `Started: ${conv.created_at}\n`;
  if (conv.summary) transcript += `Summary: ${conv.summary}\n`;
  transcript += `----------------------------------------\n\n`;

  conv.messages.forEach(m => {
    const roleLabel = m.role === 'user' ? 'User' : 'Ivan';
    transcript += `[${roleLabel}] (${formatTime(m.created_at)}):\n${m.content}\n\n`;
  });

  navigator.clipboard.writeText(transcript).then(() => {
    toast('Transcript copied to clipboard!', 'success');
  }).catch(() => {
    toast('Failed to copy transcript', 'error');
  });
}

function openDeleteConvModal() {
  const conv = state.activeConvDetail;
  if (!conv) return;
  state.deletePending = { type: 'conversation', id: conv.id };
  $('modal-delete-conv-msg').textContent = `Are you sure you want to delete session "${conv.session_id.slice(0, 20)}…"? All messages will be permanently deleted.`;
  show($('modal-delete-conv'));
}

$('modal-delete-conv-cancel').addEventListener('click', () => {
  hide($('modal-delete-conv'));
  state.deletePending = { type: null, id: null };
});

$('modal-delete-conv-confirm').addEventListener('click', async () => {
  const convId = state.deletePending.id;
  if (!convId) return;
  hide($('modal-delete-conv'));
  try {
    await apiJSON(`/conversations/${convId}`, { method: 'DELETE' });
    toast('Conversation deleted successfully', 'success');
    state.activeConvDetail = null;
    state.convs.activeId = null;
    show($('conv-transcript-empty'));
    hide($('conv-transcript-content'));
    loadConversations();
    loadStats();
  } catch (err) {
    toast('Failed to delete: ' + err.message, 'error');
  } finally {
    state.deletePending = { type: null, id: null };
  }
});

$('conv-search-input').addEventListener('input', debounce((e) => {
  state.convs.search = e.target.value.trim();
  state.convs.page = 1;
  loadConversations();
}, 300));

$('conv-search-btn').addEventListener('click', () => {
  state.convs.search = $('conv-search-input').value.trim();
  state.convs.page = 1;
  loadConversations();
});

$('conv-refresh-btn').addEventListener('click', loadConversations);
$('conv-copy-btn').addEventListener('click', copyTranscript);
$('conv-delete-btn').addEventListener('click', openDeleteConvModal);

// ------------------------------------------------------------------ Provenance & Knowledge Correction
window.quickRateMessage = async (msgId, isHelpful) => {
  if (!state.activeConvDetail) return;
  try {
    const res = await apiJSON(`/messages/${msgId}/evaluation`, {
      method: 'POST',
      body: JSON.stringify({
        conversation_id: state.activeConvDetail.id,
        is_helpful: isHelpful,
        reason: isHelpful ? 'accurate' : 'other',
      }),
    });

    const msg = state.activeConvDetail.messages.find(m => m.id === msgId);
    if (msg) msg.evaluations = [res];

    const hBtn = $(`btn-helpful-${msgId}`);
    const uhBtn = $(`btn-unhelpful-${msgId}`);
    if (hBtn) hBtn.classList.toggle('active-helpful', isHelpful);
    if (uhBtn) uhBtn.classList.toggle('active-unhelpful', !isHelpful);

    toast(isHelpful ? 'Response marked as helpful' : 'Response marked as unhelpful', 'success');
  } catch (err) {
    toast('Failed to record rating: ' + err.message, 'error');
  }
};

window.openProvenanceDrawer = (msgId) => {
  if (!state.activeConvDetail) return;
  const msg = state.activeConvDetail.messages.find(m => m.id === msgId);
  if (!msg) return;

  state.activeProvMsgId = msgId;

  // 1. Message preview & Direct Correction prefill
  const msgPreviewEl = $('drawer-msg-preview');
  if (msgPreviewEl) msgPreviewEl.textContent = msg.content;

  const directInput = $('direct-correct-answer');
  if (directInput) {
    directInput.value = msg.content || '';
  }
  const directResult = $('direct-correct-result');
  if (directResult) {
    hide(directResult);
    directResult.innerHTML = '';
  }

  // 2. Evaluation status
  const evalItem = msg.evaluations && msg.evaluations.length ? msg.evaluations[0] : null;
  const isHelpful = evalItem?.is_helpful === true;
  const isUnhelpful = evalItem?.is_helpful === false;

  const badgeEl = $('drawer-eval-badge');
  if (badgeEl) {
    if (isHelpful) {
      badgeEl.textContent = '👍 Accurate';
      badgeEl.className = 'badge badge-lead';
    } else if (isUnhelpful) {
      badgeEl.textContent = '👎 Disliked';
      badgeEl.className = 'badge badge-delete';
    } else {
      badgeEl.textContent = 'Unrated';
      badgeEl.className = 'badge';
    }
  }

  const hBtn = $('btn-eval-helpful');
  const uhBtn = $('btn-eval-unhelpful');
  if (hBtn) hBtn.classList.toggle('active-helpful', isHelpful);
  if (uhBtn) uhBtn.classList.toggle('active-unhelpful', isUnhelpful);

  if (isUnhelpful) {
    show($('eval-form-box'));
    if ($('eval-reason')) $('eval-reason').value = evalItem?.reason || 'incorrect_fact';
    if ($('eval-notes')) $('eval-notes').value = evalItem?.notes || '';
  } else {
    hide($('eval-form-box'));
    if ($('eval-reason')) $('eval-reason').value = 'incorrect_fact';
    if ($('eval-notes')) $('eval-notes').value = '';
  }

  // 3. Retrieved Chunks
  const chunks = msg.msg_metadata?.retrieved_chunks || [];
  if ($('drawer-chunk-badge')) {
    $('drawer-chunk-badge').textContent = `${chunks.length} Chunks`;
  }

  const sourcesList = $('drawer-sources-list');
  if (sourcesList) {
    if (!chunks.length) {
      sourcesList.innerHTML = `<p class="muted" style="padding:10px 0;">No knowledge base chunks were used for this response (e.g. conversational response, greeting, or booking action).</p>`;
    } else {
      const isViewer = state.user?.role === 'viewer';
      sourcesList.innerHTML = chunks.map((c, idx) => {
        const simPercent = c.similarity_score ? (c.similarity_score * 100).toFixed(1) + '%' : '—';
        const docName = c.document_name || 'Document';
        const heading = c.heading_path ? escHtml(c.heading_path) : 'Top Level';
        const content = c.content || '';
        const chunkId = c.chunk_id;

        return `
          <div class="source-chunk-card" id="source-card-${chunkId}">
            <div class="source-chunk-top">
              <span class="source-doc-name">📄 ${escHtml(docName)}</span>
              <span class="source-sim-pill" title="Similarity match score">${simPercent} Match</span>
            </div>
            <div class="source-heading">📌 <span>${heading}</span></div>
            <div class="source-content-box" id="chunk-display-${chunkId}">${escHtml(content)}</div>
            
            <div class="chunk-edit-wrapper hidden" id="chunk-edit-wrap-${chunkId}">
              <textarea class="textarea" id="chunk-edit-input-${chunkId}">${escHtml(content)}</textarea>
              <div style="display:flex;justify-content:flex-end;gap:6px;">
                <button class="btn btn-ghost btn-sm" onclick="cancelEditSourceChunk('${chunkId}')">Cancel</button>
                <button class="btn btn-primary btn-sm" onclick="saveAndRetrainChunk('${chunkId}')">Save & Retrain</button>
              </div>
            </div>

            ${!isViewer && chunkId ? `
              <div class="source-card-actions" id="chunk-actions-${chunkId}">
                <button class="btn btn-ghost btn-sm" onclick="startEditSourceChunk('${chunkId}')">✏️ Edit & Retrain</button>
                <button class="btn btn-danger btn-sm" onclick="quickExcludeSourceChunk('${chunkId}')">🚫 Exclude</button>
              </div>
            ` : ''}
          </div>
        `;
      }).join('');
    }
  }

  show($('drawer-provenance'));
};

$('drawer-prov-close')?.addEventListener('click', () => hide($('drawer-provenance')));

// Approach 1: Save Correction & Auto-Retrain Knowledge Base
$('btn-direct-correct')?.addEventListener('click', async () => {
  if (!state.activeProvMsgId || !state.activeConvDetail) return;
  const answerEl = $('direct-correct-answer');
  const correctedAnswer = answerEl?.value.trim();
  if (!correctedAnswer) {
    toast('Please enter the corrected answer', 'error');
    return;
  }
  const category = $('direct-correct-category')?.value || 'incorrect_fact';
  const notes = $('direct-correct-notes')?.value.trim() || '';

  const btn = $('btn-direct-correct');
  const btnText = $('btn-direct-correct-text');
  const spinner = $('btn-direct-correct-spinner');
  const resultBox = $('direct-correct-result');

  if (btn) btn.disabled = true;
  if (spinner) show(spinner);
  if (btnText) btnText.textContent = 'Auto-Retraining Vector DB...';

  try {
    const res = await apiJSON(`/messages/${state.activeProvMsgId}/direct-correct`, {
      method: 'POST',
      body: JSON.stringify({
        conversation_id: state.activeConvDetail.id,
        corrected_answer: correctedAnswer,
        issue_category: category,
        notes: notes,
        sync_disk_file: true,
      }),
    });

    const badgeEl = $('drawer-eval-badge');
    if (badgeEl) {
      badgeEl.textContent = '✅ Retrained';
      badgeEl.className = 'badge badge-lead';
    }

    if (resultBox) {
      show(resultBox);
      resultBox.innerHTML = `
        <div class="result-success-box">
          <div style="font-weight:600; color:#34d399; margin-bottom:4px;">
            🎉 Successfully Retrained & Re-Indexed In-Place!
          </div>
          <div class="text-sm muted">
            Document: <strong>${escHtml(res.document_name)}</strong> &bull; Tokens: <strong>${res.token_count}</strong><br/>
            Disk File Synced: <strong>${res.disk_file_synced ? 'Yes' : 'No'}</strong>
          </div>
        </div>
      `;
    }

    if (res.chunk_id) {
      const card = $(`source-card-${res.chunk_id}`);
      if (card) {
        card.classList.add('is-updated');
        const dispEl = $(`chunk-display-${res.chunk_id}`);
        if (dispEl) dispEl.textContent = correctedAnswer;
      }
    }

    toast(`Retrained in-place: ${res.document_name} (${res.token_count} tokens)`, 'success', 5000);
  } catch (err) {
    toast('Retraining failed: ' + err.message, 'error');
    if (resultBox) {
      show(resultBox);
      resultBox.innerHTML = `<div class="result-error-box">Retraining error: ${escHtml(err.message)}</div>`;
    }
  } finally {
    if (btn) btn.disabled = false;
    if (spinner) hide(spinner);
    if (btnText) btnText.textContent = '🚀 Save Correction & Auto-Retrain Knowledge Base';
  }
});


$('btn-eval-helpful')?.addEventListener('click', () => {
  $('btn-eval-helpful').classList.add('active-helpful');
  $('btn-eval-unhelpful').classList.remove('active-unhelpful');
  hide($('eval-form-box'));
  if (state.activeProvMsgId) {
    quickRateMessage(state.activeProvMsgId, true);
    const badgeEl = $('drawer-eval-badge');
    if (badgeEl) {
      badgeEl.textContent = '👍 Accurate';
      badgeEl.className = 'badge badge-lead';
    }
  }
});

$('btn-eval-unhelpful')?.addEventListener('click', () => {
  $('btn-eval-unhelpful').classList.add('active-unhelpful');
  $('btn-eval-helpful').classList.remove('active-helpful');
  show($('eval-form-box'));
});

$('btn-submit-eval')?.addEventListener('click', async () => {
  if (!state.activeProvMsgId || !state.activeConvDetail) return;
  const reason = $('eval-reason')?.value;
  const notes = $('eval-notes')?.value.trim();

  try {
    const res = await apiJSON(`/messages/${state.activeProvMsgId}/evaluation`, {
      method: 'POST',
      body: JSON.stringify({
        conversation_id: state.activeConvDetail.id,
        is_helpful: false,
        reason: reason,
        notes: notes,
      }),
    });

    const msg = state.activeConvDetail.messages.find(m => m.id === state.activeProvMsgId);
    if (msg) msg.evaluations = [res];

    const hBtn = $(`btn-helpful-${state.activeProvMsgId}`);
    const uhBtn = $(`btn-unhelpful-${state.activeProvMsgId}`);
    if (hBtn) hBtn.classList.remove('active-helpful');
    if (uhBtn) uhBtn.classList.add('active-unhelpful');

    const badgeEl = $('drawer-eval-badge');
    if (badgeEl) {
      badgeEl.textContent = '👎 Disliked';
      badgeEl.className = 'badge badge-delete';
    }

    toast('Feedback recorded: Inaccurate', 'success');
  } catch (err) {
    toast('Failed to save feedback: ' + err.message, 'error');
  }
});

window.startEditSourceChunk = (chunkId) => {
  hide($(`chunk-display-${chunkId}`));
  hide($(`chunk-actions-${chunkId}`));
  show($(`chunk-edit-wrap-${chunkId}`));
};

window.cancelEditSourceChunk = (chunkId) => {
  show($(`chunk-display-${chunkId}`));
  show($(`chunk-actions-${chunkId}`));
  hide($(`chunk-edit-wrap-${chunkId}`));
};

window.saveAndRetrainChunk = async (chunkId) => {
  const inputEl = $(`chunk-edit-input-${chunkId}`);
  const newContent = inputEl?.value.trim();
  if (!newContent) {
    toast('Chunk content cannot be empty', 'error');
    return;
  }

  try {
    const res = await apiJSON(`/kb/chunks/${chunkId}/quick-correct`, {
      method: 'POST',
      body: JSON.stringify({
        new_content: newContent,
        sync_disk_file: true,
        reason: 'Corrected via chat evaluation drawer',
      }),
    });

    const dispEl = $(`chunk-display-${chunkId}`);
    if (dispEl) dispEl.textContent = newContent;
    cancelEditSourceChunk(chunkId);

    const card = $(`source-card-${chunkId}`);
    if (card) card.classList.add('is-updated');

    toast(`Chunk retrained & re-embedded! (${res.token_count} tokens)`, 'success', 5000);
  } catch (err) {
    toast('Failed to retrain chunk: ' + err.message, 'error');
  }
};

window.quickExcludeSourceChunk = async (chunkId) => {
  const reason = prompt('Reason for excluding this chunk from future chatbot retrieval:', 'Inaccurate / outdated fact');
  if (reason === null) return;

  try {
    await apiJSON(`/kb/chunks/${chunkId}/quick-exclude`, {
      method: 'POST',
      body: JSON.stringify({ reason: reason || 'Excluded via transcript feedback' }),
    });

    const card = $(`source-card-${chunkId}`);
    if (card) {
      card.classList.add('is-excluded');
      const actions = $(`chunk-actions-${chunkId}`);
      if (actions) actions.innerHTML = `<span class="badge badge-delete">Excluded from retrieval</span>`;
    }

    toast('Chunk excluded from future chatbot queries', 'success');
  } catch (err) {
    toast('Failed to exclude chunk: ' + err.message, 'error');
  }
};

// ------------------------------------------------------------------ Bootstrap

async function init() {
  const token = getToken();
  if (token) {
    try {
      await loadMe();
      showApp();
      switchView('dashboard');
    } catch {
      clearTokens();
      showLogin();
    }
  } else {
    showLogin();
  }
}

init();
