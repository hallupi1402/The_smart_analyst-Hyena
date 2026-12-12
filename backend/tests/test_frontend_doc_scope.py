"""Exercise frontend PDF selection and chat doc_id wiring via Node.js."""

import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required")
def test_frontend_chat_scopes_requests_to_selected_pdf_and_clears_for_broad_search() -> None:
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...names) => names.forEach(n => set.add(n)),
    remove: (...names) => names.forEach(n => set.delete(n)),
    toggle: (name, force) => {
      if (force === undefined) {
        if (set.has(name)) { set.delete(name); return false; }
        set.add(name); return true;
      }
      if (force) { set.add(name); return true; }
      set.delete(name); return false;
    },
    contains: (name) => set.has(name),
    toArray: () => [...set],
  };
}

function makeElement(id = '', extra = {}) {
  const listeners = {};
  const el = {
    id,
    value: '',
    textContent: '',
    disabled: false,
    title: '',
    dataset: {},
    style: {},
    files: [],
    classList: makeClassList(extra.classes || []),
    _innerHTML: '',
    children: [],
    listeners,
    addEventListener: (type, fn) => {
      listeners[type] = listeners[type] || [];
      listeners[type].push(fn);
    },
    dispatchEvent: (type, event = {}) => {
      for (const fn of listeners[type] || []) {
        fn({ preventDefault() {}, stopPropagation() {}, ...event });
      }
    },
    appendChild: (child) => {
      el.children.push(child);
      return child;
    },
    remove: () => {},
    removeAttribute: (name) => {
      if (name === 'title') el.title = '';
    },
    querySelector: (selector) => {
      if (selector === '.msg-bubble') {
        if (!el._bubble) el._bubble = makeElement();
        return el._bubble;
      }
      if (selector === '.msg-body') {
        if (!el._body) el._body = makeElement();
        return el._body;
      }
      if (selector === '.msg-citations') return null;
      return null;
    },
    querySelectorAll: () => [],
    ...extra,
  };
  Object.defineProperty(el, 'innerHTML', {
    configurable: true,
    get: () => el._innerHTML,
    set: (val) => {
      el._innerHTML = String(val);
    },
  });
  return el;
}

const elements = {
  'chat-input': makeElement('chat-input'),
  'btn-send': makeElement('btn-send'),
  'btn-close-sources': makeElement('btn-close-sources'),
  'btn-clear-selected-doc': makeElement('btn-clear-selected-doc'),
  'selected-doc-chip': makeElement('selected-doc-chip', { classes: ['hidden'] }),
  'selected-doc-name': makeElement('selected-doc-name'),
  'chat-company': makeElement('chat-company'),
  'chat-year': makeElement('chat-year'),
  'chat-messages': makeElement('chat-messages'),
  'filter-company': makeElement('filter-company'),
  'filter-year': makeElement('filter-year'),
  'doc-list': makeElement('doc-list'),
  'toast-container': makeElement('toast-container'),
  'btn-upload-header': makeElement('btn-upload-header'),
  'btn-upload-sidebar': makeElement('btn-upload-sidebar'),
  'btn-close-modal': makeElement('btn-close-modal'),
  'modal-backdrop': makeElement('modal-backdrop'),
  'btn-cancel-upload': makeElement('btn-cancel-upload'),
  'file-input': makeElement('file-input'),
  'drop-zone': makeElement('drop-zone'),
  'btn-submit-upload': makeElement('btn-submit-upload'),
  'source-viewer': makeElement('source-viewer'),
  'source-viewer-content': makeElement('source-viewer-content'),
  'source-viewer-title': makeElement('source-viewer-title'),
};

let docItems = [];
const docListEl = elements['doc-list'];
Object.defineProperty(docListEl, 'innerHTML', {
  configurable: true,
  get: () => docListEl._innerHTML,
  set: (html) => {
    docListEl._innerHTML = String(html);
    docItems = [];
    const regex = /class="doc-item([^"]*)"\s+data-id="([^"]+)"/g;
    let match;
    while ((match = regex.exec(docListEl._innerHTML)) !== null) {
      const classes = ['doc-item', ...match[1].trim().split(/\s+/).filter(Boolean)];
      docItems.push(makeElement('', { classes, dataset: { id: match[2] } }));
    }
  },
});
docListEl.querySelectorAll = (selector) => {
  if (selector === '.doc-item') return docItems;
  return [];
};

const documentMock = {
  getElementById: (id) => elements[id] || null,
  querySelector: () => null,
  querySelectorAll: () => [],
  createElement: () => {
    const el = makeElement();
    el.firstElementChild = makeElement();
    return el;
  },
};

const docsPayload = [
  {
    doc_id: 'doc-fpt-1',
    filename: 'FPT_2025_7.pdf',
    company: 'FPT',
    year: 2025,
    status: 'completed',
    total_chunks: 44,
  },
  {
    doc_id: 'doc-fpt-2',
    filename: '20250903-FPT-update-VN.pdf',
    company: 'FPT',
    year: 2025,
    status: 'completed',
    total_chunks: 50,
  },
];

const fetchCalls = [];
let streamBehavior = 'ok';

function makeStreamBody(chunks) {
  const encoder = new TextEncoder();
  let index = 0;
  return {
    getReader: () => ({
      read: async () => {
        if (index >= chunks.length) return { done: true, value: undefined };
        return { done: false, value: encoder.encode(chunks[index++]) };
      },
    }),
  };
}

const fetchMock = async (url, init = {}) => {
  const parsedBody = init.body ? JSON.parse(init.body) : null;
  fetchCalls.push({ url, body: parsedBody });

  if (url === '/api/v1/documents/') {
    return { ok: true, json: async () => docsPayload };
  }
  if (url === '/api/v1/query/stream') {
    if (streamBehavior === 'http_error') {
      return { ok: false, status: 502 };
    }
    if (streamBehavior === 'sse_error') {
      return {
        ok: true,
        body: makeStreamBody(['data: {"error": "stream broken"}\n\n']),
      };
    }
    return {
      ok: true,
      body: makeStreamBody([
        'data: {"token": "Doanh thu"}\n\n',
        'data: {"sources": [{"index": 1, "type": "table", "company": "FPT", "page": 3, "score": 0.9, "preview": "..."}]}\n\n',
        'data: [DONE]\n\n',
      ]),
    };
  }
  if (url === '/api/v1/query/') {
    return {
      ok: true,
      json: async () => ({
        answer: 'Fallback answer',
        sources: [{ index: 1, type: 'table', company: 'FPT', page: 3, score: 0.9, preview: '...' }],
      }),
    };
  }
  throw new Error(`Unexpected fetch: ${url}`);
};

const context = vm.createContext({
  console,
  document: documentMock,
  window: { confirm: () => true },
  fetch: fetchMock,
  TextEncoder,
  TextDecoder,
  setTimeout: () => 1,
  clearTimeout: () => {},
  setInterval: () => 1,
  clearInterval: () => {},
});

for (const file of ['utils.js', 'api.js', 'upload.js', 'chat.js']) {
  const code = fs.readFileSync(path.join(process.cwd(), 'frontend/js', file), 'utf8');
  vm.runInContext(code, context, { filename: file });
}
const { Chat, DocList } = vm.runInContext('({ Chat, DocList })', context);

async function run() {
  Chat.init();
  await DocList.refresh();

  // 1. Select second FPT 2025 PDF
  assert.equal(docItems.length, 2);
  docItems[1].dispatchEvent('click');

  assert.equal(DocList.getSelectedDocId(), 'doc-fpt-2');
  assert.equal(elements['selected-doc-name'].textContent, '20250903-FPT-update-VN.pdf');
  assert.equal(elements['selected-doc-chip'].classList.contains('hidden'), false);
  assert.equal(elements['chat-company'].value, 'FPT');
  assert.equal(elements['chat-year'].value, '2025');

  // Auto-refresh preserves active state
  await DocList.refresh();
  assert.equal(docItems[1].classList.contains('active'), true);
  assert.equal(DocList.getSelectedDocId(), 'doc-fpt-2');

  // 2. Streaming query sends selected doc_id
  streamBehavior = 'ok';
  elements['chat-input'].value = 'Doanh thu là bao nhiêu?';
  elements['btn-send'].dispatchEvent('click');
  await new Promise(resolve => setTimeout(resolve, 20));

  const streamCall = fetchCalls.find(c => c.url === '/api/v1/query/stream');
  assert.equal(streamCall.body.doc_id, 'doc-fpt-2');
  assert.equal(streamCall.body.company, 'FPT');
  assert.equal(streamCall.body.year, 2025);

  // 3. Stream SSE error triggers fallback regular query with same doc_id
  fetchCalls.length = 0;
  streamBehavior = 'sse_error';
  elements['chat-input'].value = 'Chi tiết lợi nhuận?';
  elements['btn-send'].dispatchEvent('click');
  await new Promise(resolve => setTimeout(resolve, 20));

  assert.equal(fetchCalls[0].url, '/api/v1/query/stream');
  assert.equal(fetchCalls[0].body.doc_id, 'doc-fpt-2');
  assert.equal(fetchCalls[1].url, '/api/v1/query/');
  assert.equal(fetchCalls[1].body.doc_id, 'doc-fpt-2');

  // 4. Clear selected PDF restores broad search
  elements['btn-clear-selected-doc'].dispatchEvent('click');
  assert.equal(DocList.getSelectedDocId(), null);
  assert.equal(elements['selected-doc-chip'].classList.contains('hidden'), true);
  assert.equal(elements['chat-company'].value, '');
  assert.equal(elements['chat-year'].value, '');

  fetchCalls.length = 0;
  streamBehavior = 'ok';
  elements['chat-input'].value = 'So sánh toàn bộ báo cáo';
  elements['btn-send'].dispatchEvent('click');
  await new Promise(resolve => setTimeout(resolve, 20));

  assert.equal(fetchCalls[0].url, '/api/v1/query/stream');
  assert.equal(fetchCalls[0].body.doc_id, null);
  assert.equal(fetchCalls[0].body.company, null);
  assert.equal(fetchCalls[0].body.year, null);

  // 5. Manually changing chat-company clears pinned doc_id without wiping user's new filter
  docItems[0].dispatchEvent('click');
  assert.equal(DocList.getSelectedDocId(), 'doc-fpt-1');
  elements['chat-company'].value = '';
  elements['chat-company'].dispatchEvent('change');
  assert.equal(DocList.getSelectedDocId(), null);
  assert.equal(elements['selected-doc-chip'].classList.contains('hidden'), true);
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    completed = subprocess.run(
        ["node", "-e", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"Frontend JS test failed:\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
