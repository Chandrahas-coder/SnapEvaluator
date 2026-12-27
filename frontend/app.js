const $ = (s) => document.querySelector(s);

let batchId = null;
let papers = [];
let fields = [];
let queuedFiles = [];

function esc(v = '') {
  return String(v).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

async function api(path, options = {}) {
  const r = await fetch('/api' + path, options);
  let data = {};
  try {
    data = await r.json();
  } catch {
    // non-JSON response
  }
  if (!r.ok) {
    throw new Error(data.error || 'Request failed');
  }
  return data;
}

function showView(view) {
  const isSheet = view === 'sheet';
  $('#scan-section').classList.toggle('active', !isSheet);
  $('#marksheet-section').classList.toggle('active', isSheet);
  document.querySelectorAll('.nav-pill').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === view);
  });
}

document.querySelectorAll('.nav-pill').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (btn.dataset.view === 'sheet' && batchId) {
      openMarksheet();
    } else if (btn.dataset.view === 'scan') {
      showView('scan');
    }
  });
});

$('#brandHome').addEventListener('click', (e) => {
  e.preventDefault();
  showView('scan');
});

$('#backToScan').addEventListener('click', () => showView('scan'));

const input = $('#fileInput');
const box = $('#uploadBox');
const selected = $('#selectedFiles');
const button = $('#uploadButton');

input.addEventListener('change', () => addFiles(input.files));

function addFiles(fileList) {
  const seen = new Set(queuedFiles.map((f) => `${f.name}:${f.size}`));
  for (const f of [...fileList]) {
    if (/\.(jpe?g|png|pdf)$/i.test(f.name) && !seen.has(`${f.name}:${f.size}`)) {
      queuedFiles.push(f);
      seen.add(`${f.name}:${f.size}`);
    }
  }
  selected.hidden = !queuedFiles.length;
  selected.innerHTML = queuedFiles.length
    ? `<strong>${queuedFiles.length} file(s) queued:</strong> ` + queuedFiles.map((f) => esc(f.name)).join(' · ')
    : '';
  button.disabled = !queuedFiles.length;
}

box.addEventListener('dragover', (e) => {
  e.preventDefault();
  box.classList.add('drag');
});
box.addEventListener('dragleave', () => box.classList.remove('drag'));
box.addEventListener('drop', (e) => {
  e.preventDefault();
  box.classList.remove('drag');
  addFiles(e.dataTransfer.files);
});

button.addEventListener('click', async () => {
  if (!queuedFiles.length) return;
  const fd = new FormData();
  queuedFiles.forEach((f) => fd.append('files', f));
  button.disabled = true;
  $('#progress').hidden = false;
  $('#progressBar').style.width = '30%';
  $('#uploadStatus').textContent = `Extracting roll numbers & marks from ${queuedFiles.length} file(s)…`;
  $('#globalStatus').textContent = 'Extracting…';

  try {
    const result = await api('/upload', { method: 'POST', body: fd });
    batchId = result.batch_id;
    queuedFiles = [];
    input.value = '';
    selected.hidden = true;
    $('#progressBar').style.width = '100%';
    $('#uploadStatus').textContent = `Extracted ${result.total} paper(s) into sheet.`;
    $('#navSheet').disabled = false;
    $('#openMarksheet').hidden = false;
    await openMarksheet();
  } catch (err) {
    $('#uploadStatus').textContent = err.message;
    $('#globalStatus').textContent = 'Error';
  } finally {
    button.disabled = !queuedFiles.length;
  }
});

$('#openMarksheet').addEventListener('click', () => openMarksheet());

async function openMarksheet() {
  if (!batchId) return;
  showView('sheet');
  await loadPapers();
}

async function loadPapers() {
  if (!batchId) return;
  try {
    const data = await api(`/batches/${batchId}/papers`);
    papers = data.papers || [];
    fields = data.fields || [];
    $('#batchTitle').textContent = `Bundle #${batchId} · ${papers.length} paper(s)`;
    $('#globalStatus').textContent = `${papers.length} paper(s)`;
    $('#downloadButton').disabled = papers.length === 0;
    $('#reviewPanel').hidden = true;
    renderDeck();
    renderTable();
  } catch (err) {
    $('#exportStatus').textContent = err.message;
  }
}

function renderDeck() {
  const deck = $('#paperDeck');
  const uploaded = papers.filter((p) => !p.absent && p.id != null);
  deck.hidden = !uploaded.length;
  if (!uploaded.length) {
    deck.innerHTML = '';
    return;
  }
  deck.innerHTML = uploaded.map((p) => `
    <button type="button" class="paper-card" data-paper-id="${p.id}" title="${esc(p.source_name || '')}">
      <img src="/api/papers/${p.id}/image" alt="${esc(p.roll_number || p.source_name || 'Paper')}">
      <span class="paper-card-label">${esc(p.roll_number || `Page ${p.page || 1}`)}</span>
    </button>
  `).join('');

  deck.querySelectorAll('.paper-card').forEach((card) => {
    card.addEventListener('click', () => {
      const target = document.querySelector(`#marksheetBody input[data-id="${card.dataset.paperId}"]`);
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'center' });
        target.focus();
      }
    });
  });
}

function renderTable() {
  const headers = ['Roll Number', ...fields];
  $('#marksheetHead').innerHTML = `<tr>${headers.map((h) => `<th>${esc(h)}</th>`).join('')}</tr>`;
  $('#marksheetBody').innerHTML = papers.map((p, rowIdx) => {
    const val = p.values || {};
    const flags = new Set(p.flags || []);
    const isAbsent = Boolean(p.absent);
    const cells = headers.map((h) => {
      if (h === 'Roll Number') {
        if (isAbsent) {
          return `<td><span>${esc(p.roll_number || '')}</span><span class="absent-tag">Absent</span></td>`;
        }
        return `<td><input data-row="${rowIdx}" data-id="${p.id}" data-field="roll_number" type="text" placeholder="—" value="${esc(p.roll_number || '')}"></td>`;
      }
      const v = val[h];
      if (isAbsent) {
        return `<td>${v == null ? '' : esc(v)}</td>`;
      }
      const cls = flags.has(h) ? ' class="cell-flagged" title="Uncertain handwriting — please verify"' : '';
      return `<td${cls}><input data-row="${rowIdx}" data-id="${p.id}" data-field="${esc(h)}" type="number" step="0.5" value="${v == null ? '' : esc(v)}"></td>`;
    }).join('');
    return `<tr class="${isAbsent ? 'row-absent' : ''}">${cells}</tr>`;
  }).join('') || `<tr><td colspan="${headers.length}">No papers processed yet.</td></tr>`;

  document.querySelectorAll('#marksheetBody input').forEach((cellInput) => {
    cellInput.addEventListener('change', async () => {
      try {
        const res = await api(`/papers/${cellInput.dataset.id}/values`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            field: cellInput.dataset.field,
            value: cellInput.value,
          }),
        });
        cellInput.closest('td')?.classList.remove('cell-flagged');
        if (res.values) {
          const rowIdx = cellInput.dataset.row;
          ['Part A Total', 'Part B Total', 'Part A + B Total'].forEach((totField) => {
            const totEl = document.querySelector(`#marksheetBody input[data-row="${rowIdx}"][data-field="${totField}"]`);
            if (totEl && res.values[totField] != null) totEl.value = res.values[totField];
          });
        }
        $('#exportStatus').textContent = 'Updated.';
      } catch (err) {
        $('#exportStatus').textContent = err.message;
      }
    });
  });
}

$('#downloadButton').addEventListener('click', async () => {
  if (!batchId) return;
  try {
    const r = await fetch(`/api/batches/${batchId}/export`);
    if (!r.ok) {
      const d = await r.json();
      throw new Error(d.error || 'Export failed');
    }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `marksheet_bundle_${batchId}.xlsx`;
    a.click();
    URL.revokeObjectURL(url);
    $('#exportStatus').textContent = `Downloaded marksheet_bundle_${batchId}.xlsx`;
  } catch (err) {
    $('#exportStatus').textContent = err.message;
  }
});

async function init() {
  try {
    await api('/health');
    const batches = await api('/batches');
    if (batches.length) {
      batchId = batches[0].id;
      $('#navSheet').disabled = false;
      $('#openMarksheet').hidden = false;
      $('#globalStatus').textContent = `Bundle #${batchId}`;
    }
  } catch {
    $('#globalStatus').textContent = 'Offline';
  }
}

init();
