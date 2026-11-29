import React, { useEffect, useState } from 'react';
import { Save, Cpu, CheckCircle2 } from 'lucide-react';
import { api } from '../services/api';

export default function SettingsPage({ onChanged }) {
  const [settings, setSettings] = useState(null);
  const [modelsInfo, setModelsInfo] = useState(null);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  const load = async () => {
    try {
      const [sRes, mRes] = await Promise.all([api.getSettings(), api.listModels()]);
      setSettings(sRes.settings);
      setModelsInfo(mRes);
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleSave = async (e) => {
    e.preventDefault();
    if (!settings) return;
    setError('');
    setMessage('');

    if (Number(settings.chunk_overlap_tokens) >= Number(settings.chunk_size_tokens)) {
      setError('Chunk overlap must be smaller than chunk size.');
      return;
    }

    setSaving(true);
    try {
      const payload = {
        execution_mode: settings.execution_mode,
        llm_backend: settings.llm_backend,
        llm_model_path: settings.llm_model_path,
        cpu_threads: Number(settings.cpu_threads),
        gpu_layers: Number(settings.gpu_layers),
        context_window: Number(settings.context_window),
        batch_size: Number(settings.batch_size),
        temperature: Number(settings.temperature),
        top_p: Number(settings.top_p),
        max_tokens: Number(settings.max_tokens),
        repeat_penalty: Number(settings.repeat_penalty),
        embedding_model: settings.embedding_model,
        embedding_device: settings.embedding_device,
        reranker_model: settings.reranker_model,
        reranker_enabled: Boolean(settings.reranker_enabled),
        reranker_device: settings.reranker_device,
        chunk_size_tokens: Number(settings.chunk_size_tokens),
        chunk_overlap_tokens: Number(settings.chunk_overlap_tokens),
        dense_top_k: Number(settings.dense_top_k),
        bm25_top_k: Number(settings.bm25_top_k),
        rerank_top_k: Number(settings.rerank_top_k),
        max_context_chunks: Number(settings.max_context_chunks),
        ocr_enabled: Boolean(settings.ocr_enabled),
        sqlite_path: settings.sqlite_path,
        documents_dir: settings.documents_dir,
        log_level: settings.log_level,
      };
      const res = await api.updateSettings(payload, true);
      setSettings(res.settings);
      setMessage(
        'Configuration saved and applied.' +
          (res.reindexed ? ` Re-indexed ${res.reindex_summary?.reindexed || 0} document(s) for updated embedding model.` : '')
      );
      await load();
      if (onChanged) onChanged();
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  };

  const handleLoadModel = async (path) => {
    setError('');
    setMessage('Loading GGUF model...');
    try {
      const res = await api.loadModel(path);
      setMessage(`Loaded ${res.model_name} on ${res.device} (${res.backend}, gpu_layers=${res.gpu_layers}).`);
      await load();
      if (onChanged) onChanged();
    } catch (err) {
      setError(err.message);
    }
  };

  if (!settings) {
    return <div className="p-6 text-sm text-slate-400">Loading settings...</div>;
  }

  return (
    <div className="h-full overflow-y-auto p-6 space-y-6">
      <div>
        <h1 className="text-xl font-bold text-white">System Settings & Local Models</h1>
        <p className="text-xs text-slate-400">
          Configure hardware execution mode, local GGUF models, embeddings, reranking, chunking, and storage paths.
        </p>
      </div>

      {message && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-300">
          {message}
        </div>
      )}
      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Local GGUF Models */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Cpu className="h-4 w-4 text-cyan-400" /> Local GGUF Models (models/llm/)
          </h3>
          {modelsInfo?.active_llm?.model_name && (
            <span className="text-xs text-emerald-300">
              Active: {modelsInfo.active_llm.model_name} ({modelsInfo.active_llm.device})
            </span>
          )}
        </div>
        <div className="space-y-2">
          {(modelsInfo?.llm_models || []).map((m) => (
            <div key={m.path} className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs">
              <div>
                <div className="flex items-center gap-2 font-semibold text-white">
                  <span>{m.name}</span>
                  {m.quantization && <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-cyan-300">{m.quantization}</span>}
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-slate-300">{m.suitability}</span>
                  {m.active && (
                    <span className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                      <CheckCircle2 className="h-3 w-3" /> Active
                    </span>
                  )}
                </div>
                <div className="mt-1 text-slate-400">
                  Size: {m.size_mb} MB · Est RAM: {m.estimated_ram_mb} MB · Recommended GPU layers: {m.recommended_gpu_layers} · {m.notes}
                </div>
              </div>
              <button
                type="button"
                onClick={() => handleLoadModel(m.path)}
                className="rounded-lg bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500"
              >
                {m.active ? 'Reload' : 'Load Model'}
              </button>
            </div>
          ))}
          {(modelsInfo?.llm_models || []).length === 0 && (
            <p className="text-xs text-slate-500">
              No .gguf models found in models/llm/. Run scripts/download_models.py or place a .gguf file in models/llm/.
            </p>
          )}
        </div>
      </div>

      {/* Configuration Form */}
      <form onSubmit={handleSave} className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-5 text-xs">
        <div className="grid gap-4 md:grid-cols-3">
          <label className="space-y-1">
            <span className="text-slate-300">Execution Mode</span>
            <select
              value={settings.execution_mode}
              onChange={(e) => setSettings({ ...settings, execution_mode: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            >
              <option value="auto">Automatic (Recommended)</option>
              <option value="gpu_preferred">GPU Preferred (with CPU fallback)</option>
              <option value="cpu_only">CPU Only (Disable GPU)</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">CPU Threads (0 = Auto)</span>
            <input
              type="number"
              min={0}
              max={256}
              value={settings.cpu_threads}
              onChange={(e) => setSettings({ ...settings, cpu_threads: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">GPU Layers (-1 = Auto, 0 = CPU)</span>
            <input
              type="number"
              min={-1}
              max={512}
              value={settings.gpu_layers}
              onChange={(e) => setSettings({ ...settings, gpu_layers: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1 md:col-span-2">
            <span className="text-slate-300">LLM Model Path (blank = auto-select best GGUF)</span>
            <input
              value={settings.llm_model_path}
              onChange={(e) => setSettings({ ...settings, llm_model_path: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Context Window</span>
            <input
              type="number"
              min={512}
              max={131072}
              value={settings.context_window}
              onChange={(e) => setSettings({ ...settings, context_window: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Temperature</span>
            <input
              type="number"
              step="0.05"
              min={0}
              max={2}
              value={settings.temperature}
              onChange={(e) => setSettings({ ...settings, temperature: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Top-p</span>
            <input
              type="number"
              step="0.05"
              min={0.05}
              max={1}
              value={settings.top_p}
              onChange={(e) => setSettings({ ...settings, top_p: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Max Generated Tokens</span>
            <input
              type="number"
              min={32}
              max={16384}
              value={settings.max_tokens}
              onChange={(e) => setSettings({ ...settings, max_tokens: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Embedding Model</span>
            <input
              value={settings.embedding_model}
              onChange={(e) => setSettings({ ...settings, embedding_model: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Reranker Model</span>
            <input
              value={settings.reranker_model}
              onChange={(e) => setSettings({ ...settings, reranker_model: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Logging Level</span>
            <select
              value={settings.log_level}
              onChange={(e) => setSettings({ ...settings, log_level: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            >
              <option value="DEBUG">DEBUG</option>
              <option value="INFO">INFO</option>
              <option value="WARNING">WARNING</option>
              <option value="ERROR">ERROR</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Chunk Size (tokens)</span>
            <input
              type="number"
              min={128}
              max={2048}
              value={settings.chunk_size_tokens}
              onChange={(e) => setSettings({ ...settings, chunk_size_tokens: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Chunk Overlap (tokens)</span>
            <input
              type="number"
              min={0}
              max={512}
              value={settings.chunk_overlap_tokens}
              onChange={(e) => setSettings({ ...settings, chunk_overlap_tokens: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Dense / BM25 Top-K</span>
            <div className="grid grid-cols-2 gap-2">
              <input
                type="number"
                min={1}
                max={200}
                value={settings.dense_top_k}
                onChange={(e) => setSettings({ ...settings, dense_top_k: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              />
              <input
                type="number"
                min={1}
                max={200}
                value={settings.bm25_top_k}
                onChange={(e) => setSettings({ ...settings, bm25_top_k: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              />
            </div>
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Rerank Top-K / Max Context</span>
            <div className="grid grid-cols-2 gap-2">
              <input
                type="number"
                min={1}
                max={50}
                value={settings.rerank_top_k}
                onChange={(e) => setSettings({ ...settings, rerank_top_k: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              />
              <input
                type="number"
                min={1}
                max={30}
                value={settings.max_context_chunks}
                onChange={(e) => setSettings({ ...settings, max_context_chunks: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              />
            </div>
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">SQLite Database Path</span>
            <input
              value={settings.sqlite_path}
              onChange={(e) => setSettings({ ...settings, sqlite_path: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="text-slate-300">Document Storage Path</span>
            <input
              value={settings.documents_dir}
              onChange={(e) => setSettings({ ...settings, documents_dir: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-800 pt-4">
          <div className="flex flex-wrap gap-6">
            <label className="inline-flex items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={settings.reranker_enabled}
                onChange={(e) => setSettings({ ...settings, reranker_enabled: e.target.checked })}
              />
              Enable Cross-Encoder Reranking
            </label>
            <label className="inline-flex items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={settings.ocr_enabled}
                onChange={(e) => setSettings({ ...settings, ocr_enabled: e.target.checked })}
              />
              Enable CPU OCR for Scanned PDFs
            </label>
          </div>
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
          >
            <Save className="h-4 w-4" /> {saving ? 'Applying...' : 'Save & Apply Settings'}
          </button>
        </div>
      </form>

      {/* External Site Embed Snippets */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Embeddable External Site Chat Window
            </h3>
            <p className="mt-0.5 text-slate-400">
              Displays only conversation messages and Online/Offline status with zero technical metadata exposed.
            </p>
          </div>
          <a
            href="/embed"
            target="_blank"
            rel="noreferrer"
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 font-medium text-cyan-300 hover:bg-slate-700"
          >
            Open Widget Preview
          </a>
        </div>

        <div className="grid gap-3 lg:grid-cols-2">
          <div>
            <div className="mb-1 text-[11px] font-medium text-slate-300">Floating Bubble Script (External HTML)</div>
            <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3 text-[11px] text-slate-300">
{`<script
  src="${window.location.origin}/embed-widget.js"
  data-title="Assistant"
  data-theme="dark"
  data-position="bottom-right"
></script>`}
            </pre>
          </div>
          <div>
            <div className="mb-1 text-[11px] font-medium text-slate-300">Direct Iframe Embed</div>
            <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3 text-[11px] text-slate-300">
{`<iframe
  src="${window.location.origin}/embed?title=Assistant&theme=dark"
  style="width:100%;height:560px;border:0;border-radius:12px;"
  title="Chat Assistant"
></iframe>`}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}

