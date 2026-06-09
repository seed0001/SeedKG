/* ================================================================
   Cognitive Architecture — Frontend Application
   ================================================================ */

const API = {
  post: async (path, body) => {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const text = await r.text();
    let data;
    try { data = JSON.parse(text); } catch { throw new Error(text.slice(0, 200)); }
    if (!r.ok) { const msg = data?.detail?.error || data?.detail || `HTTP ${r.status}`; throw new Error(msg); }
    return data;
  },
  get: async path => {
    const r = await fetch(path);
    const text = await r.text();
    try { return JSON.parse(text); } catch { throw new Error(text.slice(0, 200)); }
  },
};

/* ---- State ---- */
const state = {
  lastTrace: null,
  engine: 'template',
  cy: null,
  nodeListCache: [],
  ttsEnabled: true,
  ttsVoice: 'en-US-AndrewNeural',
  currentAudio: null,
};

/* ================================================================
   Init
   ================================================================ */

document.addEventListener('DOMContentLoaded', async () => {
  await loadStats();
  await loadGamification();
  setupInput();
  setupMic();
  setupTabs();
  setupGraphModal();
  setupHints();
  setupDivider();
  loadTTSPrefs();
});

/* ================================================================
   Stats bar
   ================================================================ */

async function loadStats() {
  try {
    const s = await API.get('/api/stats');
    document.getElementById('stat-nodes').textContent = s.total_nodes;
    document.getElementById('stat-edges').textContent = s.total_edges;
    const eb = document.getElementById('engine-badge');
    if (s.engine.includes('Anthropic')) {
      eb.textContent = 'Claude'; eb.className = 'engine-badge claude'; state.engine = 'claude';
    } else if (s.engine.toLowerCase().includes('openrouter')) {
      eb.textContent = 'OR/' + (s.engine.split('/').pop() || 'OR'); eb.className = 'engine-badge openrouter'; eb.title = s.engine; state.engine = 'openrouter';
    } else if (s.engine.toLowerCase().includes('ollama')) {
      eb.textContent = 'Ollama/' + (s.engine.split('/').pop() || 'ollama'); eb.className = 'engine-badge ollama'; eb.title = s.engine; state.engine = 'ollama';
    } else {
      eb.textContent = 'Template'; eb.className = 'engine-badge template'; state.engine = 'template';
    }
  } catch (e) { console.warn('Stats load failed:', e); }
}

/* ================================================================
   Gamification
   ================================================================ */

async function loadGamification() {
  try {
    const g = await API.get('/api/gamification');
    updateGamHUD(g);
  } catch(e) {}
}

function updateGamHUD(g) {
  document.getElementById('gam-icon').textContent  = g.level_icon || '⚪';
  document.getElementById('gam-pts').textContent   = (g.points || 0) + ' pts';
  document.getElementById('gam-level').textContent = g.level || 'Novice';
  // Panel
  document.getElementById('gp-icon').textContent   = g.level_icon || '⚪';
  document.getElementById('gp-level').textContent  = g.level || 'Novice';
  document.getElementById('gp-pts').textContent    = (g.points || 0) + ' points';
  document.getElementById('gp-taught').textContent = g.concepts_taught || 0;
  document.getElementById('gp-queries').textContent = g.queries_made || 0;
  document.getElementById('gp-corrections').textContent = g.corrections_made || 0;
  // Progress bar
  const pts = g.points || 0;
  const next = g.next_threshold;
  const LEVELS = [[0,'Novice'],[50,'Apprentice'],[150,'Scholar'],[400,'Sage'],[900,'Oracle'],[2000,'Architect']];
  let prevThreshold = 0;
  for (const [t] of LEVELS) { if (pts >= t) prevThreshold = t; }
  if (next) {
    const pct = Math.min(100, Math.round(((pts - prevThreshold) / (next - prevThreshold)) * 100));
    document.getElementById('gam-progress-bar').style.width = pct + '%';
    document.getElementById('gp-next-label').textContent = (next - pts) + ' pts to next level';
  } else {
    document.getElementById('gam-progress-bar').style.width = '100%';
    document.getElementById('gp-next-label').textContent = 'Max level reached!';
  }
}

function toggleGamPanel() {
  const panel = document.getElementById('gam-panel');
  const overlay = document.getElementById('gam-overlay');
  const isOpen = panel.classList.contains('open');
  panel.classList.toggle('open', !isOpen);
  overlay.classList.toggle('open', !isOpen);
}

function showPtsPopup(earned) {
  if (!earned) return;
  const el = document.getElementById('pts-popup');
  el.textContent = '+' + earned + ' pts';
  el.style.display = 'block';
  setTimeout(() => { el.style.display = 'none'; }, 2200);
}

/* ================================================================
   TTS (Edge TTS via backend)
   ================================================================ */

function loadTTSPrefs() {
  const saved = localStorage.getItem('tts-enabled');
  state.ttsEnabled = saved !== 'false';
  updateTTSBtn();
}

function toggleTTS() {
  state.ttsEnabled = !state.ttsEnabled;
  localStorage.setItem('tts-enabled', state.ttsEnabled);
  updateTTSBtn();
  if (!state.ttsEnabled && state.currentAudio) {
    state.currentAudio.pause();
    state.currentAudio = null;
  }
}

function updateTTSBtn() {
  const btn = document.getElementById('tts-toggle');
  btn.textContent = state.ttsEnabled ? '🔊' : '🔇';
  btn.classList.toggle('active', state.ttsEnabled);
  btn.title = state.ttsEnabled ? 'Voice on — tap to mute' : 'Voice off — tap to unmute';
}

async function speakText(text) {
  if (!state.ttsEnabled) return;
  // Stop any current audio
  if (state.currentAudio) { state.currentAudio.pause(); state.currentAudio = null; }
  // Strip markdown for cleaner speech
  const clean = text.replace(/[#*`_~\[\]()>]/g, '').replace(/\n+/g, ' ');
  try {
    const resp = await fetch('/api/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: clean, voice: state.ttsVoice }),
    });
    if (!resp.ok) return;
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    state.currentAudio = audio;
    audio.play();
    audio.onended = () => { URL.revokeObjectURL(url); state.currentAudio = null; };
  } catch(e) { console.warn('TTS failed:', e); }
}

/* ================================================================
   Input & send
   ================================================================ */

function setupInput() {
  const input = document.getElementById('query-input');
  const btn   = document.getElementById('send-btn');
  btn.addEventListener('click', () => sendMessage());
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  });
}

function setupMic() {
  const micBtn = document.getElementById('mic-btn');
  const input  = document.getElementById('query-input');
  if (!micBtn) return;

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) { micBtn.style.display = 'none'; return; }

  const recognition = new SpeechRecognition();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = 'en-US';

  let isListening = false;
  let userStopped = false;

  micBtn.addEventListener('click', () => {
    if (isListening) {
      userStopped = true;
      recognition.stop();
    }
    else {
      userStopped = false;
      input.value = '';
      recognition.start();
    }
  });

  recognition.onstart = () => {
    isListening = true;
    micBtn.classList.add('recording');
    micBtn.title = 'Tap to stop';
    input.placeholder = 'Listening...';
  };

  recognition.onend = () => {
    isListening = false;
    micBtn.classList.remove('recording');
    micBtn.title = 'Voice input';
    input.placeholder = 'Ask or teach...';
    if (userStopped && input.value.trim()) {
      sendMessage();
    }
    userStopped = false;
  };

  recognition.onerror = (event) => {
    if (event.error === 'not-allowed') toast('Microphone access denied', 'error');
    recognition.stop();
  };

  recognition.onresult = (event) => {
    let transcript = '';
    for (let i = 0; i < event.results.length; ++i) {
      transcript += event.results[i][0].transcript;
    }
    if (transcript.trim()) {
      input.value = transcript.trim();
    }
  };
}

function setupHints() {
  document.querySelectorAll('.hint').forEach(h => {
    h.addEventListener('click', () => {
      document.getElementById('query-input').value = h.dataset.query;
      sendMessage();
    });
  });
}

async function sendMessage() {
  const input = document.getElementById('query-input');
  const text  = input.value.trim();
  if (!text) return;

  input.value = '';
  setBusy(true);

  appendUserMessage(text);
  const typingId = showTyping();

  try {
    const trace = await API.post('/api/process', { text });
    removeTyping(typingId);
    state.lastTrace = trace;
    appendSystemMessage(trace);
    renderEvidence(trace);
    await loadStats();
    // Update gamification
    if (trace.gamification) {
      updateGamHUD(trace.gamification);
      showPtsPopup(trace.gamification.earned);
    }
    // Speak response
    if (!trace.is_learning) speakText(trace.response);
  } catch (err) {
    removeTyping(typingId);
    appendError('Request failed: ' + (err.message || err));
  } finally {
    setBusy(false);
  }
}

function setBusy(busy) {
  const btn = document.getElementById('send-btn');
  btn.disabled = busy;
  btn.innerHTML = busy
    ? '<span class="dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span>'
    : '&#9658;';
}

/* ================================================================
   Chat messages
   ================================================================ */

function appendUserMessage(text) {
  const msgs = document.getElementById('messages');
  msgs.querySelector('.welcome')?.remove();
  const el = document.createElement('div');
  el.className = 'message user';
  el.innerHTML = `<div class="msg-label">You</div><div class="msg-bubble">${escHtml(text)}</div>`;
  msgs.appendChild(el);
  scrollMessages();
}

function appendSystemMessage(trace) {
  const msgs = document.getElementById('messages');
  const el = document.createElement('div');
  const isLearn  = trace.is_learning;
  const isTask   = trace.is_task_execution;
  el.className = `message ${isLearn ? 'learn' : isTask ? 'task' : 'system'}`;

  const responseHtml = (isLearn || isTask) ? escHtml(trace.response) : marked.parse(trace.response);
  const traceId  = 'trace-' + Date.now();
  const noteCount = trace.evidence?.retrieved_notes?.length ?? 0;
  const stepCount = trace.execution_trace?.steps?.length ?? 0;
  const gam = trace.gamification;
  const ptsHtml = gam?.earned ? `<span class="msg-pts">+${gam.earned} pts</span>` : '';

  const sourceBtn = isTask && stepCount > 0
    ? `<button class="msg-source-btn task-source-btn" onclick="focusExecution(this)" title="View execution trace">
        &#9654; ${stepCount} step${stepCount !== 1 ? 's' : ''}
        &middot; ${trace.execution_trace?.status ?? ''}
       </button>`
    : noteCount > 0
      ? `<button class="msg-source-btn" onclick="focusEvidence(this)" title="View evidence">
          &#9741; ${noteCount} node${noteCount !== 1 ? 's' : ''}
          ${trace.evidence?.traversal_steps?.length > 0 ? `&middot; ${trace.evidence.traversal_steps.length} steps` : ''}
         </button>`
      : '';

  const footerHtml = `
    <div class="msg-footer">
      ${sourceBtn}
      ${ptsHtml}
      <span class="msg-ms">${trace.processing_time_ms.toFixed(0)}ms</span>
      <span class="msg-time">${new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}</span>
    </div>`;

  const label = isLearn ? 'System — Knowledge Updated'
              : isTask  ? `Task — ${trace.execution_trace?.procedure_name ?? 'Procedure'}`
              : 'Cognitive OS';

  el.innerHTML = `
    <div class="msg-label">${label}</div>
    <div class="msg-bubble" id="${traceId}">${responseHtml}</div>
    ${footerHtml}
  `;
  msgs.appendChild(el);
  scrollMessages();
}

function appendError(msg) {
  const msgs = document.getElementById('messages');
  const el = document.createElement('div');
  el.className = 'message error';
  el.innerHTML = `<div class="msg-label">Error</div><div class="msg-bubble">${escHtml(msg)}</div>`;
  msgs.appendChild(el);
  scrollMessages();
}

function showTyping() {
  const id = 'typing-' + Date.now();
  const el = document.createElement('div');
  el.id = id; el.className = 'typing-indicator';
  el.innerHTML = `<div class="dots"><div class="dot"></div><div class="dot"></div><div class="dot"></div></div> Thinking...`;
  document.getElementById('messages').appendChild(el);
  scrollMessages();
  return id;
}

function removeTyping(id) { document.getElementById(id)?.remove(); }

function scrollMessages() {
  const msgs = document.getElementById('messages');
  msgs.scrollTop = msgs.scrollHeight;
}

function focusEvidence(btn) {
  btn.classList.toggle('active');
  switchTab('tab-evidence');
  if (window.innerWidth <= 768) mobileTab('evidence');
}

function focusExecution(btn) {
  btn.classList.toggle('active');
  switchTab('tab-execution');
  if (window.innerWidth <= 768) mobileTab('evidence');
}

/* ================================================================
   Evidence rendering
   ================================================================ */

function renderEvidence(trace) {
  const ev = trace.evidence || {};

  if (trace.is_learning) {
    document.getElementById('tab-evidence').innerHTML = _buildLearningHtml(trace.learning_result || {});
    document.getElementById('tab-traversal').innerHTML = _emptyState('&#9862;', 'No traversal — this was a knowledge update.');
    document.getElementById('tab-inference').innerHTML = _emptyState('&#9675;', 'No inference chain for knowledge updates.');
    document.getElementById('tab-execution').innerHTML = _emptyState('&#9654;', 'No execution — this was a knowledge update.');
    _setCounts(0, 0, 0, 0);
    return;
  }

  if (trace.is_task_execution) {
    document.getElementById('tab-execution').innerHTML = _buildExecutionHtml(trace.execution_trace || {});
    document.getElementById('tab-evidence').innerHTML  = _emptyState('&#9741;', 'No evidence retrieval — this was a task execution.');
    document.getElementById('tab-traversal').innerHTML = _emptyState('&#9862;', 'No graph traversal for task execution.');
    document.getElementById('tab-inference').innerHTML = _emptyState('&#9675;', 'No inference chain for task execution.');
    const stepCount = (trace.execution_trace?.steps || []).length;
    _setCounts(0, 0, 0, stepCount);
    switchTab('tab-execution');
    return;
  }

  document.getElementById('tab-evidence').innerHTML  = _buildEvidenceHtml(ev);
  document.getElementById('tab-traversal').innerHTML = _buildTraversalHtml(ev.traversal_steps || []);
  document.getElementById('tab-inference').innerHTML = _buildInferenceHtml(ev.inference_chain || []);
  document.getElementById('tab-execution').innerHTML = _emptyState('&#9654;', 'No task execution — this was a knowledge query.');
  _setCounts((ev.retrieved_notes||[]).length, (ev.traversal_steps||[]).length, (ev.inference_chain||[]).length, 0);
  switchTab('tab-evidence');
}

function _setCounts(notes, traversal, inference, steps) {
  document.getElementById('count-notes').textContent     = notes;
  document.getElementById('count-traversal').textContent = traversal;
  document.getElementById('count-inference').textContent = inference;
  document.getElementById('count-steps').textContent     = steps;
}

function _emptyState(icon, text) {
  return `<div class="empty-state"><div class="empty-icon">${icon}</div><p>${text}</p></div>`;
}

function _buildLearningHtml(lr) {
  let body = '';
  if (lr.subject) {
    body += `<div style="margin-bottom:10px">
      <span class="chip chip-blue">${escHtml(lr.subject)}</span>
      <span style="margin:0 8px;color:var(--text-muted);font-family:var(--mono)">--${escHtml(lr.relation)}--&gt;</span>
      <span class="chip chip-purple">${escHtml(lr.object)}</span>
    </div>`;
  }
  (lr.nodes_created||[]).forEach(n => { body += `<div style="font-size:12px;color:var(--green);margin-bottom:3px">+ Created: <strong>${escHtml(n)}</strong></div>`; });
  (lr.edges_created||[]).forEach(e => { body += `<div style="font-size:12px;font-family:var(--mono);color:var(--green);margin-bottom:3px">+ ${escHtml(e)}</div>`; });
  (lr.edges_updated||[]).forEach(e => { body += `<div style="font-size:12px;font-family:var(--mono);color:var(--yellow);margin-bottom:3px">~ ${escHtml(e)}</div>`; });
  if (lr.is_correction) body += `<div style="color:var(--orange);font-size:12px;margin-top:8px">&#9888; Correction applied — history preserved</div>`;
  if (lr.raw_memory) body += `<div style="color:var(--text-muted);font-size:12px;margin-top:6px">Stored as unstructured memory node</div>`;
  return `<div class="ev-section"><div class="ev-section-header">Knowledge Graph Update</div><div class="ev-section-body">${body || '<span style="color:var(--text-dim)">No structural changes</span>'}</div></div>`;
}

function _buildEvidenceHtml(ev) {
  const concepts = ev.query_concepts || [];
  const seeds    = ev.seed_nodes     || [];
  const notes    = ev.retrieved_notes || [];
  const scores   = ev.confidence_scores || {};

  const conceptsBody = concepts.length ? concepts.map(c => `<span class="chip chip-blue">${escHtml(c)}</span>`).join('') : '<span style="color:var(--text-dim);font-size:12px">—</span>';
  const seedsBody    = seeds.length    ? seeds.map(s => `<span class="chip chip-green">${escHtml(s)}</span>`).join('')   : '<span style="color:var(--text-dim);font-size:12px">—</span>';

  let html = `
    <div class="ev-section">
      <div class="ev-section-header">Extracted Concepts <span class="badge">${concepts.length}</span></div>
      <div class="ev-section-body"><div class="chips">${conceptsBody}</div></div>
    </div>
    <div class="ev-section">
      <div class="ev-section-header">Seed Nodes <span class="badge">${seeds.length}</span></div>
      <div class="ev-section-body"><div class="chips">${seedsBody}</div></div>
    </div>
    <div class="ev-section">
      <div class="ev-section-header">Retrieved Notes <span class="badge">${notes.length}</span></div>
      <div class="ev-section-body">${_buildNotesHtml(notes)}</div>
    </div>`;

  const confHtml = _buildConfidenceHtml(scores);
  if (confHtml) html += `<div class="ev-section"><div class="ev-section-header">Confidence Scores</div><div class="ev-section-body">${confHtml}</div></div>`;
  return html;
}

function _buildNotesHtml(notes) {
  if (!notes.length) return '<div style="color:var(--text-dim);font-size:12px;padding:4px 0">Nothing retrieved</div>';
  return notes.map((n, i) => {
    const hopClass = n.hops === 0 ? 'seed' : n.hops === 1 ? 'hop1' : n.hops === 2 ? 'hop2' : 'hop3';
    const hopLabel = n.hops === 0 ? 'seed' : `+${n.hops}`;
    const mc = methodColor(n.method);
    return `<div class="note-card" id="nc-${i}">
      <div class="note-card-header" onclick="toggleCard('nc-${i}')">
        <span class="type-badge type-${escHtml(n.type)}">${escHtml(n.type)}</span>
        <span class="note-name">${escHtml(n.name)}</span>
        <span class="hops-badge ${hopClass}">${hopLabel}</span>
        <span class="chip chip-${mc}" style="font-size:10px;padding:1px 6px">${escHtml(n.method)}</span>
        <span class="note-score">${n.score.toFixed(3)}</span>
      </div>
      <div class="note-card-body">
        <div class="note-reason">${escHtml(n.reason)}</div>
        <div style="display:flex;gap:8px;margin:4px 0;flex-wrap:wrap">
          <span style="font-size:11px;color:var(--text-muted)">Conf: <strong style="color:var(--text)">${(n.confidence*100).toFixed(0)}%</strong></span>
          <span style="font-size:11px;color:var(--text-muted)">Source: <strong style="color:var(--text)">${escHtml(n.source)}</strong></span>
          ${n.tags.length ? `<span style="font-size:11px;color:var(--text-muted)">Tags: <strong style="color:var(--text)">${n.tags.map(escHtml).join(', ')}</strong></span>` : ''}
        </div>
        ${n.content_preview ? `<div class="note-preview">${escHtml(n.content_preview)}</div>` : ''}
      </div>
    </div>`;
  }).join('');
}

function _buildConfidenceHtml(scores) {
  const entries = Object.entries(scores).sort((a, b) => b[1] - a[1]).slice(0, 15);
  if (!entries.length) return '';
  const max = entries[0][1] || 1;
  return '<div class="conf-list">' + entries.map(([name, val]) => {
    const pct = Math.round((val / max) * 100);
    return `<div class="conf-item">
      <span class="conf-name" title="${escHtml(name)}">${escHtml(name)}</span>
      <div class="conf-bar-track"><div class="conf-bar-fill" style="width:${pct}%"></div></div>
      <span class="conf-val">${val.toFixed(3)}</span>
    </div>`;
  }).join('') + '</div>';
}

function _buildTraversalHtml(steps) {
  if (!steps.length) return _emptyState('&#9862;', 'No graph traversal — answered from seed nodes.');
  const stepsHtml = steps.map(s => {
    const arrow = s.direction === 'outbound' ? '&rarr;' : '&larr;';
    return `<div class="traversal-step">
      <span class="tnode chip chip-blue" onclick="inspectNodeByName('${escHtml(s.from)}')">${escHtml(s.from)}</span>
      <span class="tarrow"><span class="tarrow-line"></span><span class="trel">${escHtml(s.relation)}</span><span class="tarrow-line"></span>${arrow}</span>
      <span class="tnode chip chip-purple" onclick="inspectNodeByName('${escHtml(s.to)}')">${escHtml(s.to)}</span>
      <span class="tconf">${(s.confidence*100).toFixed(0)}%</span>
    </div>`;
  }).join('');
  return `<div class="ev-section"><div class="ev-section-header">Graph Traversal Path <span class="badge">${steps.length} steps</span></div><div class="ev-section-body"><div class="traversal-chain">${stepsHtml}</div></div></div>`;
}

function _buildInferenceHtml(chain) {
  if (!chain.length) return _emptyState('&#9675;', 'No inference chain for this query.');
  const stepsHtml = chain.map(step => {
    let cls, icon;
    if      (step.startsWith('[Direct'))               { cls = 'direct';          icon = '&#9679;'; }
    else if (step.startsWith('[Inherit'))               { cls = 'inherit';         icon = '&#8593;'; }
    else if (step.startsWith('[Graph traversal path'))  { cls = 'traversal-label'; icon = '&#9135;'; }
    else if (step.trim().startsWith("'"))               { cls = 'traversal-step';  icon = ''; }
    else                                                { cls = 'other';           icon = '&#9675;'; }
    return `<div class="inference-step ${cls}"><span class="inf-icon">${icon}</span><span>${escHtml(step)}</span></div>`;
  }).join('');
  return `<div class="ev-section"><div class="ev-section-header">Full Inference Chain <span class="badge">${chain.length} steps</span></div><div class="ev-section-body"><div class="inference-list">${stepsHtml}</div></div></div>`;
}

function _buildExecutionHtml(et) {
  if (!et || !et.procedure_name) return _emptyState('&#9654;', 'No execution trace available.');

  const statusColor = et.status === 'ok' ? 'var(--green)' : et.status === 'failed' ? 'var(--red)' : 'var(--yellow)';
  const statusIcon  = et.status === 'ok' ? '&#10003;' : et.status === 'failed' ? '&#10007;' : '&#9651;';

  // Summary header
  let html = `
    <div class="exec-summary">
      <div class="exec-summary-name">
        <span class="type-badge type-procedure">procedure</span>
        <strong>${escHtml(et.procedure_name)}</strong>
      </div>
      <div class="exec-summary-meta">
        <span class="exec-status" style="color:${statusColor}">${statusIcon} ${escHtml(et.status)}</span>
        <span class="exec-duration">${et.duration_ms?.toFixed(0) ?? '?'}ms</span>
      </div>
      ${et.error ? `<div class="exec-error">${escHtml(et.error)}</div>` : ''}
    </div>`;

  // Resolved inputs
  const inputEntries = Object.entries(et.resolved_inputs || {});
  if (inputEntries.length) {
    html += `<div class="ev-section">
      <div class="ev-section-header">Resolved Inputs <span class="badge">${inputEntries.length}</span></div>
      <div class="ev-section-body exec-inputs">
        ${inputEntries.map(([k, v]) => `
          <div class="exec-input-row">
            <span class="exec-input-key">${escHtml(k)}</span>
            <span class="exec-input-val">${escHtml(String(v).slice(0, 120))}</span>
          </div>`).join('')}
      </div>
    </div>`;
  }

  // Step trace
  const steps = et.steps || [];
  if (steps.length) {
    const stepsHtml = steps.map((s, i) => {
      const sc = s.status === 'ok' ? 'ok' : s.status === 'failed' ? 'failed' : 'skipped';
      const si = s.status === 'ok' ? '&#10003;' : s.status === 'failed' ? '&#10007;' : '&#9675;';
      const outputs = Object.entries(s.outputs || {});
      return `<div class="step-card step-${sc}" id="sc-${i}">
        <div class="step-card-header" onclick="toggleCard('sc-${i}')">
          <span class="step-num">${i + 1}</span>
          <span class="step-action">${escHtml(s.action)}</span>
          <span class="step-id-label">${escHtml(s.step_id)}</span>
          <span class="step-status-icon step-${sc}">${si}</span>
          <span class="step-duration">${s.duration_ms?.toFixed(0) ?? '?'}ms</span>
        </div>
        <div class="step-card-body">
          ${s.error ? `<div class="step-error">${escHtml(s.error)}</div>` : ''}
          ${outputs.length ? outputs.map(([k, v]) => `
            <div class="step-output">
              <div class="step-output-key">${escHtml(k)}</div>
              <div class="step-output-val">${escHtml(String(v).slice(0, 400))}</div>
            </div>`).join('') : '<div style="color:var(--text-dim);font-size:12px">No outputs</div>'}
        </div>
      </div>`;
    }).join('');

    html += `<div class="ev-section">
      <div class="ev-section-header">Steps <span class="badge">${steps.length}</span></div>
      <div class="ev-section-body">${stepsHtml}</div>
    </div>`;
  }

  // Final outputs summary
  const finalEntries = Object.entries(et.final_outputs || {}).filter(([k]) => k !== 'trigger_input');
  if (finalEntries.length) {
    html += `<div class="ev-section">
      <div class="ev-section-header">Final Outputs <span class="badge">${finalEntries.length}</span></div>
      <div class="ev-section-body">
        ${finalEntries.map(([k, v]) => `
          <div class="step-output">
            <div class="step-output-key">${escHtml(k)}</div>
            <div class="step-output-val">${escHtml(String(v).slice(0, 500))}</div>
          </div>`).join('')}
      </div>
    </div>`;
  }

  return html;
}

/* ================================================================
   Procedures tab
   ================================================================ */

async function loadProcedures() {
  const el = document.getElementById('tab-procedures');
  el.innerHTML = '<div style="color:var(--text-muted);font-size:13px;padding:20px">Loading...</div>';
  switchTab('tab-procedures');
  try {
    const procs = await API.get('/api/procedures');
    renderProcedureList(procs, el);
  } catch(e) {
    el.innerHTML = `<div class="empty-state"><div class="empty-icon">&#9654;</div><p>Failed to load procedures</p></div>`;
  }
}

function renderProcedureList(procs, container) {
  if (!procs.length) {
    container.innerHTML = `<div class="empty-state"><div class="empty-icon">&#9654;</div><p>No procedure cards yet.<br>Add <code>.md</code> files to <code>vault/procedures/</code>.</p></div>`;
    return;
  }
  container.innerHTML = procs.map(p => {
    const triggerChips = (p.triggers || []).slice(0, 3).map(t => `<span class="chip chip-orange" style="font-size:10px">${escHtml(t)}</span>`).join('');
    const stepCount = (p.steps || []).length;
    return `<div class="proc-card" id="proc-${escHtml(p.id)}">
      <div class="proc-card-header" onclick="toggleCard('proc-${escHtml(p.id)}')">
        <span class="type-badge type-procedure">procedure</span>
        <span class="proc-name">${escHtml(p.name)}</span>
        <span class="badge">${stepCount} step${stepCount !== 1 ? 's' : ''}</span>
      </div>
      <div class="proc-card-body">
        <div class="chips" style="margin-bottom:8px">${triggerChips || '<span style="color:var(--text-dim);font-size:11px">no triggers</span>'}</div>
        ${(p.steps || []).map((s, i) => `
          <div class="proc-step-row">
            <span class="step-num">${i + 1}</span>
            <span class="step-action">${escHtml(s.action)}</span>
            <span style="color:var(--text-dim);font-size:11px;font-family:var(--mono)">${escHtml(s.id || '')}</span>
          </div>`).join('')}
      </div>
    </div>`;
  }).join('');
}

/* ================================================================
   Tabs
   ================================================================ */

function setupTabs() {
  document.querySelectorAll('.panel-tab').forEach(tab => {
    tab.addEventListener('click', () => {
      switchTab(tab.dataset.tab);
      if (tab.dataset.tab === 'tab-procedures') loadProcedures();
    });
  });
}

function switchTab(tabId) {
  document.querySelectorAll('.panel-tab').forEach(t => t.classList.toggle('active', t.dataset.tab === tabId));
  document.querySelectorAll('.tab-content').forEach(c => c.classList.toggle('active', c.id === tabId));
}

/* ================================================================
   Mobile nav
   ================================================================ */

function mobileTab(which) {
  const chatPanel = document.getElementById('chat-panel');
  const evidPanel = document.getElementById('evidence-panel');
  const navChat   = document.getElementById('nav-chat');
  const navEv     = document.getElementById('nav-evidence');
  const navNodes  = document.getElementById('nav-nodes');

  if (which === 'chat') {
    chatPanel.classList.add('active'); evidPanel.classList.remove('active');
    navChat.classList.add('active'); navEv.classList.remove('active'); navNodes.classList.remove('active');
  } else if (which === 'evidence') {
    chatPanel.classList.remove('active'); evidPanel.classList.add('active');
    navChat.classList.remove('active'); navEv.classList.add('active'); navNodes.classList.remove('active');
    switchTab('tab-evidence');
  } else if (which === 'nodes') {
    chatPanel.classList.remove('active'); evidPanel.classList.add('active');
    navChat.classList.remove('active'); navEv.classList.remove('active'); navNodes.classList.add('active');
    loadNodes();
  }
}

/* ================================================================
   Nodes tab
   ================================================================ */

async function loadNodes() {
  const el = document.getElementById('tab-nodes');
  el.innerHTML = '<div style="color:var(--text-muted);font-size:13px;padding:20px">Loading...</div>';
  switchTab('tab-nodes');
  if (window.innerWidth <= 768) {
    document.getElementById('chat-panel').classList.remove('active');
    document.getElementById('evidence-panel').classList.add('active');
    document.getElementById('nav-nodes').classList.add('active');
    document.getElementById('nav-chat').classList.remove('active');
    document.getElementById('nav-evidence').classList.remove('active');
  }
  try {
    const nodes = await API.get('/api/nodes');
    state.nodeListCache = nodes;
    renderNodeList(nodes, el);
  } catch(e) {
    el.innerHTML = `<div class="empty-state"><div class="empty-icon">&#9888;</div><p>Failed to load nodes</p></div>`;
  }
}

function renderNodeList(nodes, container) {
  if (!nodes.length) {
    container.innerHTML = `<div class="empty-state"><div class="empty-icon">&#9741;</div><p>No nodes yet.<br>Teach the system something!</p></div>`;
    return;
  }
  container.innerHTML = `
    <div style="display:flex;gap:6px;margin-bottom:8px;flex-shrink:0">
      <input id="node-search" type="text" placeholder="Search nodes..."
        style="flex:1;padding:8px 12px;background:var(--surface-2);border:1px solid var(--border);border-radius:var(--radius-sm);color:var(--text);font-size:14px;outline:none;min-height:40px">
    </div>
    <div id="node-list" class="node-list"></div>`;
  document.getElementById('node-search').addEventListener('input', e => {
    const q = e.target.value.toLowerCase();
    const filtered = q ? nodes.filter(n => n.name.toLowerCase().includes(q) || n.tags.some(t => t.includes(q))) : nodes;
    renderNodeRows(filtered);
  });
  renderNodeRows(nodes);
}

function renderNodeRows(nodes) {
  const list = document.getElementById('node-list');
  if (!list) return;
  list.innerHTML = nodes.map(n => `
    <div class="node-row" onclick="inspectNodeByName('${escHtml(n.name)}')">
      <span class="type-badge type-${n.type}">${n.type}</span>
      <span class="node-row-name">${escHtml(n.name)}</span>
      <span class="node-row-tags">${n.tags.slice(0,2).map(escHtml).join(', ')}</span>
      <span style="font-size:11px;color:var(--text-dim);font-family:var(--mono)">${(n.confidence*100).toFixed(0)}%</span>
    </div>`).join('');
}

async function inspectNodeByName(name) {
  switchTab('tab-nodes');
  try {
    const node = await API.get('/api/node/' + encodeURIComponent(name));
    renderNodeDetail(node);
  } catch(e) { toast('Node not found: ' + name, 'error'); }
}

function renderNodeDetail(node) {
  const container = document.getElementById('tab-nodes');
  const tagsHtml  = node.tags.map(t => `<span class="chip chip-blue" style="font-size:10px">${escHtml(t)}</span>`).join(' ');
  const outHtml   = node.outbound_edges.map(e => `<div class="rel-item"><span class="rel-dir" style="color:var(--green)">&#8594;</span><span class="rel-name">${escHtml(e.node_name)}</span><span class="rel-type">${escHtml(e.relation)}</span><span class="rel-conf">${(e.confidence*100).toFixed(0)}%</span></div>`).join('');
  const inHtml    = node.inbound_edges.map(e => `<div class="rel-item"><span class="rel-dir" style="color:var(--blue)">&#8592;</span><span class="rel-name">${escHtml(e.node_name)}</span><span class="rel-type">${escHtml(e.relation)}</span><span class="rel-conf">${(e.confidence*100).toFixed(0)}%</span></div>`).join('');
  const infHtml   = node.inferences.map(i => `<div class="inf-item"><span>&#8593; ${escHtml(i.relation)} &rarr; <strong>${escHtml(i.parent)}</strong></span><span style="margin-left:auto;font-size:10px;color:var(--text-dim)">${(i.confidence*100).toFixed(0)}%</span></div>`).join('');

  container.innerHTML = `
    <button class="back-btn" onclick="loadNodes()" style="margin-bottom:10px;align-self:flex-start">&#8592; Back</button>
    <div class="node-detail-card">
      <div class="node-detail-header">
        <div><span class="type-badge type-${node.type}" style="margin-right:8px">${node.type}</span><span class="node-detail-title">${escHtml(node.name)}</span></div>
        <span style="font-size:13px;color:var(--text-muted);font-family:var(--mono)">${(node.confidence*100).toFixed(0)}%</span>
      </div>
      <div class="node-detail-body">
        <div class="node-meta-grid">
          <span class="meta-label">Source</span><span class="meta-value">${escHtml(node.source)}</span>
          <span class="meta-label">Created</span><span class="meta-value">${node.created_at.slice(0,19)}</span>
          <span class="meta-label">Modified</span><span class="meta-value">${node.modified_at.slice(0,19)}</span>
        </div>
        ${node.tags.length ? `<div style="margin-bottom:10px">${tagsHtml}</div>` : ''}
        ${node.content.trim() ? `<div class="section-label">Content</div><div class="content-block">${escHtml(node.content.trim().slice(0,600))}</div>` : ''}
        ${outHtml || inHtml ? `<div class="section-label">Relationships</div><div class="rel-list">${outHtml}${inHtml}</div>` : ''}
        ${infHtml ? `<div class="section-label">Inferred Properties</div><div class="rel-list">${infHtml}</div>` : ''}
        ${node.history.length ? `<div class="section-label">History (${node.history.length})</div><div class="content-block">${node.history.map(h => `${h.timestamp?.slice(0,19)} — ${h.action}${h.reason ? ': '+h.reason : ''}`).join('\n')}</div>` : ''}
      </div>
    </div>`;
}

/* ================================================================
   Consolidation
   ================================================================ */

async function runConsolidation() {
  const el = document.getElementById('tab-consolidate');
  el.innerHTML = '<div style="color:var(--text-muted);font-size:13px;padding:20px">Running...</div>';
  switchTab('tab-consolidate');
  if (window.innerWidth <= 768) { mobileTab('evidence'); switchTab('tab-consolidate'); }
  try {
    const r = await API.post('/api/consolidate', {});
    renderConsolidation(r, el);
    await loadStats();
    toast('Consolidation complete', 'success');
  } catch(e) {
    el.innerHTML = `<div class="empty-state"><div class="empty-icon">&#9888;</div><p>Consolidation failed</p></div>`;
  }
}

function renderConsolidation(r, el) {
  const dupHtml   = r.duplicates_found.map(d => `<div class="consol-item"><strong>${escHtml(d.node1)}</strong> &approx; <strong>${escHtml(d.node2)}</strong><span style="color:var(--text-muted);font-size:11px;float:right">${(d.similarity*100).toFixed(1)}%</span></div>`).join('');
  const contraHtml= r.contradictions_found.map(c => `<div class="consol-item" style="border-color:rgba(248,81,73,0.3);background:var(--red-subtle)"><span style="color:var(--red)"><strong>${escHtml(c.node1)}</strong> contradicts <strong>${escHtml(c.node2)}</strong></span></div>`).join('');
  const abstrHtml = r.abstractions_created.map(a => `<div class="consol-item" style="border-color:rgba(63,185,80,0.3);background:var(--green-subtle)"><span style="color:var(--green)">Created: <strong>${escHtml(a.name)}</strong></span><div style="font-size:11px;color:var(--text-muted);margin-top:4px">Instances: ${a.instances.map(escHtml).join(', ')}</div></div>`).join('');
  const lowHtml   = r.low_confidence_nodes.map(n => `<div class="consol-item" style="border-color:rgba(210,153,34,0.3)"><span style="color:var(--yellow)">${escHtml(n.name)}</span><span style="color:var(--text-dim);float:right;font-size:11px">${(n.confidence*100).toFixed(1)}%</span></div>`).join('');

  el.innerHTML = `
    <div style="padding:10px;background:var(--surface-2);border:1px solid var(--border);border-radius:var(--radius);margin-bottom:8px;font-family:var(--mono);font-size:12px;color:var(--text-muted)">
      ${r.timestamp?.slice(0,19)} | ${r.graph_stats.total_nodes} nodes | ${r.graph_stats.total_edges} edges
    </div>
    ${r.duplicates_found.length ? `<div class="consol-section"><div class="consol-title">&#9888; Duplicates (${r.duplicates_found.length})</div>${dupHtml}</div>` : '<div style="color:var(--green);font-size:12px;margin-bottom:8px">&#10003; No duplicates</div>'}
    ${r.contradictions_found.length ? `<div class="consol-section"><div class="consol-title">&#9888; Contradictions (${r.contradictions_found.length})</div>${contraHtml}</div>` : '<div style="color:var(--green);font-size:12px;margin-bottom:8px">&#10003; No contradictions</div>'}
    ${r.abstractions_created.length ? `<div class="consol-section"><div class="consol-title">&#10022; Abstractions (${r.abstractions_created.length})</div>${abstrHtml}</div>` : ''}
    ${r.low_confidence_nodes.length ? `<div class="consol-section"><div class="consol-title">&#9675; Low Confidence (${r.low_confidence_nodes.length})</div>${lowHtml}</div>` : ''}
  `;
}

/* ================================================================
   Graph modal
   ================================================================ */

function setupGraphModal() {
  document.getElementById('close-graph').addEventListener('click', closeGraph);
  document.getElementById('graph-modal').addEventListener('click', e => {
    if (e.target === document.getElementById('graph-modal')) closeGraph();
  });
}

async function openGraph() {
  document.getElementById('graph-modal').classList.add('open');
  document.body.style.overflow = 'hidden';
  try {
    const data = await API.get('/api/graph');
    initCytoscape(data);
  } catch(e) { toast('Failed to load graph', 'error'); }
}

function closeGraph() {
  document.getElementById('graph-modal').classList.remove('open');
  document.body.style.overflow = '';
}

const TYPE_COLORS = { entity:'#58a6ff', concept:'#bc8cff', memory:'#3fb950', rule:'#f0883e', behavior:'#79c0ff', procedure:'#ffa657' };

function initCytoscape(data) {
  if (state.cy) { state.cy.destroy(); state.cy = null; }
  state.cy = cytoscape({
    container: document.getElementById('cy'),
    elements: [...data.nodes, ...data.edges],
    style: [
      { selector: 'node', style: { 'label': 'data(name)', 'text-valign': 'center', 'color': '#e6edf3', 'font-size': '11px', 'background-color': ele => TYPE_COLORS[ele.data('type')] || '#58a6ff', 'border-width': 2, 'border-color': ele => TYPE_COLORS[ele.data('type')] || '#58a6ff', 'border-opacity': 0.4, 'width': ele => 20 + (ele.data('confidence')||1)*16, 'height': ele => 20 + (ele.data('confidence')||1)*16, 'text-background-color': '#161b22', 'text-background-opacity': 0.85, 'text-background-padding': '3px', 'text-background-shape': 'roundrectangle', 'min-zoomed-font-size': 8 } },
      { selector: 'edge', style: { 'label': 'data(relation)', 'font-size': '9px', 'color': '#8b949e', 'width': ele => 1 + (ele.data('confidence')||1)*2, 'line-color': '#30363d', 'target-arrow-color': '#30363d', 'target-arrow-shape': 'triangle', 'curve-style': 'bezier', 'text-background-color': '#161b22', 'text-background-opacity': 0.8, 'text-background-padding': '2px', 'min-zoomed-font-size': 6, 'opacity': 0.7 } },
      { selector: 'node:selected', style: { 'border-width': 3, 'border-color': '#fff', 'border-opacity': 1 } },
      { selector: 'edge:selected', style: { 'line-color': '#58a6ff', 'target-arrow-color': '#58a6ff', 'opacity': 1 } },
    ],
    layout: { name: 'cose', animate: true, animationDuration: 600, nodeRepulsion: 8000, idealEdgeLength: 100, gravity: 80, numIter: 1000 },
    minZoom: 0.1, maxZoom: 4,
  });

  const tooltip = document.getElementById('graph-tooltip');
  const graphModal = document.getElementById('graph-modal');

  state.cy.on('mouseover', 'node', e => {
    const node = e.target, pos = e.renderedPosition, offset = graphModal.getBoundingClientRect();
    tooltip.style.display = 'block';
    tooltip.style.left = (offset.left + pos.x + 12) + 'px';
    tooltip.style.top  = (offset.top  + pos.y + 12) + 'px';
    tooltip.innerHTML = `<div class="tooltip-name">${escHtml(node.data('name'))}</div><div class="tooltip-row"><strong>Type:</strong> ${escHtml(node.data('type'))}</div><div class="tooltip-row"><strong>Confidence:</strong> ${(node.data('confidence')*100).toFixed(0)}%</div>`;
  });
  state.cy.on('mouseout', 'node', () => { tooltip.style.display = 'none'; });
  state.cy.on('tap', 'node', e => { closeGraph(); setTimeout(() => inspectNodeByName(e.target.data('name')), 100); });
}

/* ================================================================
   Engine picker
   ================================================================ */

let _orModels = [];

async function initEnginePicker() {
  try {
    const data = await API.get('/api/models');
    _orModels = data.models || [];
    const sel = document.getElementById('or-model-select');
    const free = _orModels.filter(m => m.tier === 'free');
    const paid = _orModels.filter(m => m.tier === 'paid');
    sel.innerHTML = `<optgroup label="Free tier">${free.map(m => `<option value="${escHtml(m.id)}">${escHtml(m.label)}</option>`).join('')}</optgroup><optgroup label="Paid">${paid.map(m => `<option value="${escHtml(m.id)}">${escHtml(m.label)}</option>`).join('')}</optgroup>`;
    sel.addEventListener('change', () => { const c = document.getElementById('or-custom-model'); if (c && sel.value) c.value = sel.value; });
    const customEl = document.getElementById('or-custom-model');
    if (customEl && !customEl.value && sel.value) customEl.value = sel.value;
  } catch(e) {}
}

function toggleEnginePopover(e) {
  e.stopPropagation();
  const pop = document.getElementById('engine-popover');
  pop.classList.toggle('open');
  if (pop.classList.contains('open')) initEnginePicker();
}

document.addEventListener('click', e => {
  const pop = document.getElementById('engine-popover');
  if (pop?.classList.contains('open') && !pop.contains(e.target)) pop.classList.remove('open');
});

function selectEngine(engine) {
  ['template','openrouter','claude','ollama'].forEach(e => { document.getElementById(`opt-${e}`)?.classList.toggle('selected', e === engine); });
  document.getElementById('or-model-row').style.display    = engine === 'openrouter' ? 'flex' : 'none';
  document.getElementById('or-custom-row').style.display   = engine === 'openrouter' ? 'flex' : 'none';
  document.getElementById('or-key-row').style.display      = engine === 'openrouter' ? 'flex' : 'none';
  document.getElementById('claude-key-row').style.display  = engine === 'claude'     ? 'flex' : 'none';
  document.getElementById('ollama-model-row').style.display= engine === 'ollama'     ? 'flex' : 'none';
  if (engine === 'template') applyTemplate();
  if (engine === 'ollama')   loadOllamaModels();
}

async function applyTemplate() {
  await _switchEngine('template', null);
  document.getElementById('engine-popover').classList.remove('open');
}

function toggleKeyVisibility() {
  const inp = document.getElementById('or-api-key'), btn = document.getElementById('or-key-toggle');
  if (inp.type === 'text') { inp.type = 'password'; btn.textContent = '👁'; }
  else { inp.type = 'text'; btn.textContent = '🙈'; }
}

function clearKeyStatus() { const s = document.getElementById('or-key-status'); s.style.display = 'none'; }

function _showKeyStatus(msg, ok) {
  const s = document.getElementById('or-key-status');
  s.style.display = 'block'; s.style.color = ok ? 'var(--green)' : 'var(--red)'; s.textContent = msg;
}

async function verifyOpenRouterKey() {
  const key = document.getElementById('or-api-key').value.trim();
  if (!key) { _showKeyStatus('Paste your key first', false); return; }
  _showKeyStatus('Verifying…', true);
  try {
    const r = await API.post('/api/verify-key', { api_key: key });
    if (r.valid) {
      const parts = [];
      if (r.label) parts.push(r.label);
      if (r.usage != null) parts.push(`$${(r.usage/1000).toFixed(4)} used`);
      if (r.is_free_tier) parts.push('free tier');
      _showKeyStatus('✓ Valid' + (parts.length ? ' — ' + parts.join(' · ') : ''), true);
    } else { _showKeyStatus('✗ ' + (r.error || `HTTP ${r.status}`), false); }
  } catch(e) { _showKeyStatus('✗ ' + e.message, false); }
}

async function applyOpenRouter() {
  const custom = document.getElementById('or-custom-model').value.trim();
  const model  = custom || document.getElementById('or-model-select').value;
  const key    = document.getElementById('or-api-key').value.trim();
  if (!model) { toast('Pick a model first', 'error'); return; }
  await _switchEngine('openrouter', model, key || null);
  document.getElementById('engine-popover').classList.remove('open');
}

async function applyClaude() {
  const key = document.getElementById('claude-api-key').value.trim();
  if (key) await _setEnvKey('ANTHROPIC_API_KEY', key);
  await _switchEngine('claude', null);
  document.getElementById('engine-popover').classList.remove('open');
}

async function loadOllamaModels() {
  const sel    = document.getElementById('ollama-model-select');
  const status = document.getElementById('ollama-status');
  const applyBtn = sel.parentElement.querySelector('.apply-btn');
  sel.innerHTML = '<option value="">Loading…</option>';
  if (applyBtn) applyBtn.disabled = true;
  status.style.display = 'none';
  try {
    const r = await API.get('/api/ollama-models');
    if (!r.available) {
      sel.innerHTML = '<option value="">Ollama not running</option>';
      status.style.display = 'block'; status.style.color = 'var(--red)';
      status.textContent = 'Run: ollama serve';
      return;
    }
    if (!r.models.length) {
      sel.innerHTML = '<option value="">No models found</option>';
      status.style.display = 'block'; status.style.color = 'var(--text-muted)';
      status.textContent = 'Pull one: ollama pull llama3.2';
      return;
    }
    const prev = sel.dataset.lastModel;
    sel.innerHTML = r.models.map(m => `<option value="${m}">${m}</option>`).join('');
    if (prev && r.models.includes(prev)) sel.value = prev;
    if (applyBtn) applyBtn.disabled = false;
  } catch(e) {
    sel.innerHTML = '<option value="">Could not reach Ollama</option>';
    status.style.display = 'block'; status.style.color = 'var(--red)';
    status.textContent = e.message;
  }
}

async function applyOllama() {
  const sel   = document.getElementById('ollama-model-select');
  const model = sel.value;
  if (!model) { toast('Pick a model first', 'error'); return; }
  sel.dataset.lastModel = model;
  await _switchEngine('ollama', model);
  document.getElementById('engine-popover').classList.remove('open');
}

async function _setEnvKey(name, value) {
  try { await API.post('/api/setenv', { name, value }); } catch(e) {}
}

async function _switchEngine(engine, model, apiKey) {
  try {
    const payload = { engine };
    if (model)  payload.model   = model;
    if (apiKey) payload.api_key = apiKey;
    const r = await API.post('/api/engine', payload);
    state.engine = engine;
    _updateEngineBadge(r.engine);
    toast(`Engine: ${r.engine}`, 'success');
  } catch(e) { toast(e.message, 'error'); }
}

function _updateEngineBadge(engineName) {
  const eb = document.getElementById('engine-badge');
  if (state.engine === 'template')    { eb.textContent = 'Template'; eb.className = 'engine-badge template'; eb.title = ''; }
  else if (state.engine === 'openrouter') { eb.textContent = 'OR/' + (engineName.split('/').pop() || 'OR'); eb.className = 'engine-badge openrouter'; eb.title = engineName; }
  else if (state.engine === 'ollama') { eb.textContent = 'Ollama/' + (engineName.split('/').pop() || 'ollama'); eb.className = 'engine-badge ollama'; eb.title = engineName; }
  else { eb.textContent = 'Claude'; eb.className = 'engine-badge claude'; eb.title = ''; }
}

/* ================================================================
   Reset
   ================================================================ */

function openResetModal()  { document.getElementById('reset-modal').style.display = 'flex'; }
function closeResetModal() { document.getElementById('reset-modal').style.display = 'none'; }

async function confirmReset() {
  const btn = document.getElementById('confirm-reset-btn');
  btn.textContent = 'Archiving…'; btn.style.opacity = '0.6'; btn.disabled = true;
  try {
    const r = await API.post('/api/reset', {});
    closeResetModal();
    document.getElementById('messages').innerHTML = `<div class="welcome">
      <div class="welcome-icon">&#9898;</div>
      <h2>Knowledge graph reset</h2>
      <p>${r.notes_archived} note${r.notes_archived !== 1 ? 's' : ''} archived. Start fresh:</p>
      <div class="welcome-hints">
        <div class="hint" data-query="Remember that Chance is a dog">Chance is a dog</div>
        <div class="hint" data-query="Learn: dogs are mammals">Dogs are mammals</div>
      </div></div>`;
    setupHints();
    ['tab-evidence','tab-traversal','tab-inference'].forEach(id => {
      document.getElementById(id).innerHTML = _emptyState('&#9898;', 'Graph reset. Ask something to begin.');
    });
    _setCounts(0, 0, 0);
    await loadStats();
    await loadGamification();
    toast(`Reset complete — ${r.notes_archived} notes archived`, 'success');
  } catch(e) { toast('Reset failed: ' + e.message, 'error'); }
  finally { btn.textContent = 'Archive & Reset'; btn.style.opacity = ''; btn.disabled = false; }
}

/* ================================================================
   Reload
   ================================================================ */

async function reloadVault() {
  try {
    const r = await API.post('/api/reload', {});
    await loadStats();
    toast(`Reloaded: ${r.stats.total_nodes} nodes`, 'success');
  } catch(e) { toast('Reload failed', 'error'); }
}

/* ================================================================
   Resizable divider (desktop)
   ================================================================ */

function setupDivider() {
  const divider = document.getElementById('divider');
  if (!divider) return;
  let dragging = false;
  divider.addEventListener('mousedown', () => { dragging = true; document.body.style.cursor = 'col-resize'; document.body.style.userSelect = 'none'; });
  document.addEventListener('mousemove', e => {
    if (!dragging) return;
    const app = document.getElementById('app'), rect = app.getBoundingClientRect();
    const chatW = Math.max(300, Math.min(rect.width - 300, e.clientX - rect.left));
    const pct = ((rect.width - chatW) / rect.width * 100).toFixed(1);
    app.style.gridTemplateColumns = `1fr 1px ${pct}%`;
  });
  document.addEventListener('mouseup', () => { if (dragging) { dragging = false; document.body.style.cursor = ''; document.body.style.userSelect = ''; } });
}

/* ================================================================
   Toast
   ================================================================ */

function toast(msg, type = 'info') {
  const c = document.getElementById('toast-container');
  const el = document.createElement('div');
  el.className = `toast ${type}`; el.textContent = msg;
  c.appendChild(el);
  setTimeout(() => el.remove(), 3000);
}

function toggleCard(id) { document.getElementById(id)?.classList.toggle('expanded'); }

function escHtml(str) {
  if (!str) return '';
  return String(str).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}

function methodColor(method) {
  return { name_match:'blue', keyword:'purple', tag:'green', relationship:'orange', inference:'yellow' }[method] || 'blue';
}

/* ================================================================
   Persona panel
   ================================================================ */

async function openPersonaPanel() {
  document.getElementById('persona-panel').classList.add('open');
  document.getElementById('persona-overlay').classList.add('open');
  document.getElementById('persona-btn').classList.add('active');
  try {
    const snap = await API.get('/api/persona');
    document.getElementById('persona-box').value = snap.character_description || '';
  } catch(e) {}
}

function closePersonaPanel() {
  document.getElementById('persona-panel').classList.remove('open');
  document.getElementById('persona-overlay').classList.remove('open');
  document.getElementById('persona-btn').classList.remove('active');
}

async function savePersona() {
  const text = document.getElementById('persona-box').value.trim();
  try {
    await API.post('/api/persona/text', { persona_text: text });
    toast(text ? 'Persona saved' : 'Persona cleared', 'success');
    closePersonaPanel();
  } catch(e) {
    toast('Failed to save persona: ' + e.message, 'error');
  }
}

// ── System Prompt panel ───────────────────────────────────────────────────────

async function openSysPromptPanel() {
  document.getElementById('sysprompt-panel').classList.add('open');
  document.getElementById('sysprompt-overlay').classList.add('open');
  document.getElementById('sysprompt-btn').classList.add('active');
  const status = document.getElementById('sysprompt-status');
  status.textContent = 'Loading…';
  status.style.color = 'var(--text-muted)';
  try {
    const data = await API.get('/api/system-prompt');
    document.getElementById('sysprompt-box').value = data.system_prompt || '';
    status.textContent = data.is_custom ? '(custom — edited from default)' : '(default hardwired prompt)';
    status.style.color = data.is_custom ? 'var(--orange)' : 'var(--text-muted)';
  } catch(e) {
    status.textContent = 'Failed to load: ' + e.message;
    status.style.color = 'var(--red, #f85149)';
  }
}

function closeSysPromptPanel() {
  document.getElementById('sysprompt-panel').classList.remove('open');
  document.getElementById('sysprompt-overlay').classList.remove('open');
  document.getElementById('sysprompt-btn').classList.remove('active');
}

async function saveSysPrompt() {
  const text = document.getElementById('sysprompt-box').value.trim();
  const status = document.getElementById('sysprompt-status');
  try {
    await API.post('/api/system-prompt', { system_prompt: text });
    status.textContent = text
      ? '✓ Saved — this is now the active system prompt.'
      : '✓ Reverted to hardwired default.';
    status.style.color = 'var(--green)';
    toast(text ? 'System prompt saved' : 'System prompt cleared', 'success');
  } catch(e) {
    status.textContent = 'Error: ' + e.message;
    status.style.color = 'var(--red, #f85149)';
    toast('Failed to save system prompt', 'error');
  }
}

async function clearSysPrompt() {
  document.getElementById('sysprompt-box').value = '';
  await saveSysPrompt();
}
