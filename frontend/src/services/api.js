const API_BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      ...(options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(options.headers || {}),
    },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data.detail || data.message || detail;
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  // System & Hardware
  getHealth: () => request('/health'),
  getHardwareStatus: () => request('/hardware/status'),
  refreshHardware: () => request('/hardware/refresh', { method: 'POST' }),
  switchMode: (payload) =>
    request('/hardware/mode', { method: 'POST', body: JSON.stringify(payload) }),
  getLogs: (limit = 150, level = '') =>
    request(`/logs?limit=${limit}${level ? `&level=${encodeURIComponent(level)}` : ''}`),

  // Models & Settings
  listModels: () => request('/models'),
  loadModel: (model_path) =>
    request('/models/load', { method: 'POST', body: JSON.stringify({ model_path }) }),
  unloadModel: () => request('/models/unload', { method: 'POST' }),
  reloadAllModels: () => request('/models/reload-all', { method: 'POST' }),
  getSettings: () => request('/settings'),
  updateSettings: (payload, reindexOnChange = true) =>
    request(`/settings?reindex_on_embedding_change=${reindexOnChange}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  // Documents
  listDocuments: (search = '') =>
    request(`/documents${search ? `?search=${encodeURIComponent(search)}` : ''}`),
  listJobs: () => request('/documents/jobs'),
  uploadDocuments: (files, onProgress) => {
    return new Promise((resolve, reject) => {
      const formData = new FormData();
      files.forEach((f) => formData.append('files', f));
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE}/documents/upload`);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.round((ev.loaded / ev.total) * 100));
        }
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText));
        } else {
          try {
            const err = JSON.parse(xhr.responseText);
            reject(new Error(err.detail || 'Upload failed'));
          } catch {
            reject(new Error(`Upload failed (${xhr.status})`));
          }
        }
      };
      xhr.onerror = () => reject(new Error('Network error during upload'));
      xhr.send(formData);
    });
  },
  previewDocument: (docId, page = null) =>
    request(`/documents/${docId}/preview${page ? `?page=${page}` : ''}`),
  getDocumentFileUrl: (docId) => `${API_BASE}/documents/${docId}/file`,
  reindexDocument: (docId) => request(`/documents/${docId}/reindex`, { method: 'POST' }),
  reindexAll: () => request('/documents/reindex-all', { method: 'POST' }),
  deleteDocument: (docId) => request(`/documents/${docId}`, { method: 'DELETE' }),

  // Chat & Conversations
  listConversations: () => request('/chat/conversations'),
  createConversation: (title = 'New Conversation') =>
    request(`/chat/conversations?title=${encodeURIComponent(title)}`, { method: 'POST' }),
  getMessages: (convId) => request(`/chat/conversations/${convId}/messages`),
  deleteConversation: (convId) => request(`/chat/conversations/${convId}`, { method: 'DELETE' }),
  clearConversation: (convId) => request(`/chat/conversations/${convId}/clear`, { method: 'POST' }),
  stopGeneration: (streamId) => request(`/chat/stop/${streamId}`, { method: 'POST' }),
  sendFeedback: (messageId, feedback) =>
    request(`/chat/messages/${messageId}/feedback`, {
      method: 'POST',
      body: JSON.stringify({ feedback }),
    }),

  streamChat: async (payload, handlers, abortSignal) => {
    const res = await fetch(`${API_BASE}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: abortSignal,
    });
    if (!res.ok) {
      throw new Error(`Stream request failed (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || '';
      for (const blk of blocks) {
        const lines = blk.split(/\r?\n/);
        let eventName = 'message';
        const dataLines = [];
        for (const ln of lines) {
          if (ln.startsWith('event:')) eventName = ln.slice(6).trim();
          else if (ln.startsWith('data:')) dataLines.push(ln.slice(5).trim());
        }
        if (!dataLines.length) continue;
        try {
          const parsed = JSON.parse(dataLines.join('\n'));
          if (eventName === 'meta' && handlers.onMeta) handlers.onMeta(parsed);
          else if (eventName === 'inspection' && handlers.onInspection) handlers.onInspection(parsed.inspection);
          else if (eventName === 'token' && handlers.onToken) handlers.onToken(parsed.token);
          else if (eventName === 'final' && handlers.onFinal) handlers.onFinal(parsed);
          else if (eventName === 'error' && handlers.onError) handlers.onError(parsed.error);
        } catch {
          // ignore malformed SSE chunk
        }
      }
    }
  },

  // Evaluation & Benchmarks
  listTestCases: () => request('/evaluation/cases'),
  saveTestCase: (tc) =>
    request('/evaluation/cases', { method: 'POST', body: JSON.stringify(tc) }),
  deleteTestCase: (caseId) => request(`/evaluation/cases/${caseId}`, { method: 'DELETE' }),
  seedDefaultCases: () => request('/evaluation/cases/seed-defaults', { method: 'POST' }),
  runEvaluation: (caseIds = null) =>
    request('/evaluation/run', { method: 'POST', body: JSON.stringify({ case_ids: caseIds }) }),
  listEvaluationReports: () => request('/evaluation/reports'),
  runBenchmark: () => request('/evaluation/benchmark', { method: 'POST' }),
  listBenchmarks: () => request('/evaluation/benchmarks'),
};

