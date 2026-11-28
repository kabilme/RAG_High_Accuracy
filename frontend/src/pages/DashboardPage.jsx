import React, { useEffect, useState } from 'react';
import {
  Cpu,
  HardDrive,
  Activity,
  RefreshCw,
  Zap,
  Database,
  AlertTriangle,
  Terminal,
} from 'lucide-react';
import { api } from '../services/api';

export default function DashboardPage({ onStatusUpdate }) {
  const [data, setData] = useState(null);
  const [logs, setLogs] = useState([]);
  const [switching, setSwitching] = useState(false);
  const [error, setError] = useState('');

  const load = async () => {
    try {
      const [hwRes, logRes] = await Promise.all([api.getHardwareStatus(), api.getLogs(40)]);
      setData(hwRes);
      setLogs(logRes.logs || []);
      if (onStatusUpdate && hwRes.telemetry) onStatusUpdate(hwRes.telemetry);
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    load();
    const timer = setInterval(load, 5000);
    return () => clearInterval(timer);
  }, []);

  const handleModeSwitch = async (mode) => {
    setSwitching(true);
    setError('');
    try {
      await api.switchMode({ execution_mode: mode, restart_services: true });
      await load();
    } catch (err) {
      setError(err.message);
    } finally {
      setSwitching(false);
    }
  };

  const telemetry = data?.telemetry;
  const hw = telemetry?.hardware;
  const models = telemetry?.models;
  const index = telemetry?.index;
  const primaryGpu = hw?.primary_gpu;

  return (
    <div className="h-full overflow-y-auto p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">Hardware & System Telemetry</h1>
          <p className="text-xs text-slate-400">
            Automatic GPU/CPU detection, execution mode control, and local index health.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {['auto', 'gpu_preferred', 'cpu_only'].map((mode) => (
            <button
              key={mode}
              disabled={switching}
              onClick={() => handleModeSwitch(mode)}
              className={`rounded-lg border px-3 py-1.5 text-xs font-semibold uppercase tracking-wide transition ${
                telemetry?.execution_mode === mode
                  ? 'border-cyan-400 bg-cyan-600 text-white'
                  : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'
              } disabled:opacity-50`}
            >
              {mode.replace('_', ' ')}
            </button>
          ))}
          <button
            onClick={async () => {
              await api.refreshHardware();
              await load();
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" /> Re-detect
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Top Metric Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Detected CPU</span>
            <Cpu className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 truncate text-sm font-semibold text-white" title={hw?.cpu_model}>
            {hw?.cpu_model || '...'}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            {hw?.physical_cores || 0}P / {hw?.logical_cores || 0}T · Utilization: {hw?.cpu_utilization_pct ?? 0}%
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Detected GPU</span>
            <Zap className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 truncate text-sm font-semibold text-white" title={primaryGpu?.name}>
            {primaryGpu ? primaryGpu.name : 'No GPU (CPU-only)'}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            {primaryGpu
              ? `${primaryGpu.vendor} · ${primaryGpu.total_vram_mb ? `${primaryGpu.total_vram_mb} MB` : 'Shared RAM'} · CUDA: ${primaryGpu.cuda_compatible ? 'Yes' : 'No'}`
              : 'CPU fallback active'}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>System RAM</span>
            <Activity className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 text-sm font-semibold text-white">
            {hw ? `${(hw.available_ram_mb / 1024).toFixed(1)} GB free` : '...'}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            {hw ? `${(hw.total_ram_mb / 1024).toFixed(1)} GB total · ${hw.ram_utilization_pct}% used` : ''}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Knowledge Base & Storage</span>
            <Database className="h-4 w-4 text-violet-400" />
          </div>
          <div className="mt-2 text-sm font-semibold text-white">
            {index?.total_documents ?? 0} docs · {index?.total_chunks ?? 0} chunks
          </div>
          <div className="mt-1 text-xs text-slate-400">
            Data: {index?.storage_used_mb ?? 0} MB · Models: {index?.models_used_mb ?? 0} MB · Disk free: {index?.disk_free_gb ?? 0} GB
          </div>
        </div>
      </div>

      {/* Component Execution Status */}
      <div className="grid gap-4 lg:grid-cols-3">
        {[
          { title: 'Local LLM Engine', info: models?.llm, extra: models?.llm ? `GPU Layers: ${models.llm.gpu_layers} · Threads: ${models.llm.threads} · Ctx: ${models.llm.context_window}` : '' },
          { title: 'Embedding Engine', info: models?.embedding, extra: models?.embedding ? `Dim: ${models.embedding.dimension || '-'}` : '' },
          { title: 'Cross-Encoder Reranker', info: models?.reranker, extra: models?.reranker ? `Enabled: ${models.reranker.enabled ? 'Yes' : 'No'}` : '' },
        ].map((card) => (
          <div key={card.title} className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">{card.title}</h3>
              <span
                className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                  card.info?.status === 'ready'
                    ? 'bg-emerald-500/15 text-emerald-300'
                    : card.info?.status === 'cpu_fallback'
                    ? 'bg-amber-500/15 text-amber-300'
                    : 'bg-rose-500/15 text-rose-300'
                }`}
              >
                {card.info?.status || 'unknown'}
              </span>
            </div>
            <div className="truncate text-sm font-semibold text-white">{card.info?.model_name || 'N/A'}</div>
            <div className="text-xs text-cyan-300">
              Device: {card.info?.device || '-'} · Backend: {card.info?.backend || '-'}
            </div>
            <div className="text-xs text-slate-400">{card.extra}</div>
            {card.info?.error && (
              <div className="flex items-start gap-1.5 rounded bg-amber-500/10 p-2 text-[11px] text-amber-300">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{card.info.error}</span>
              </div>
            )}
          </div>
        ))}
      </div>

      {/* Hardware Capabilities & Backends */}
      {hw && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Verified Backends & Adapters ({hw.os_version})
            </h3>
            <div className="flex flex-wrap gap-1.5">
              {(hw.compatible_backends || []).map((b) => (
                <span key={b} className="rounded bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-cyan-300">
                  {b}
                </span>
              ))}
            </div>
          </div>
          {hw.gpus?.map((g) => (
            <div key={g.index} className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-white">
                  GPU {g.index}: {g.name} ({g.vendor})
                </span>
                <span className="text-slate-400">Driver: {g.driver_version || 'N/A'}</span>
              </div>
              <p className="mt-1 text-slate-400">{g.notes}</p>
            </div>
          ))}
        </div>
      )}

      {/* Structured Logs Viewer */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <Terminal className="h-4 w-4 text-cyan-400" /> Recent Structured Events
        </div>
        <div className="max-h-64 space-y-1 overflow-y-auto font-mono text-[11px]">
          {logs.map((entry, idx) => (
            <div key={idx} className="flex gap-2 rounded px-2 py-1 hover:bg-slate-800/40">
              <span className="shrink-0 text-slate-500">{entry.timestamp?.slice(11, 19)}</span>
              <span
                className={`w-14 shrink-0 font-semibold ${
                  entry.level === 'ERROR'
                    ? 'text-rose-400'
                    : entry.level === 'WARNING'
                    ? 'text-amber-400'
                    : 'text-emerald-400'
                }`}
              >
                {entry.level}
              </span>
              <span className="text-slate-300">{entry.message}</span>
            </div>
          ))}
          {logs.length === 0 && <p className="text-slate-500">No log entries recorded yet.</p>}
        </div>
      </div>
    </div>
  );
}

