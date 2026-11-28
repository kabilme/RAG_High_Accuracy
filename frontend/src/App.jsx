import React, { useEffect, useState } from 'react';
import {
  MessageSquare,
  Files,
  Cpu,
  BarChart3,
  Settings,
  Shield,
} from 'lucide-react';
import { api } from './services/api';
import ChatPage from './pages/ChatPage';
import DocumentsPage from './pages/DocumentsPage';
import DashboardPage from './pages/DashboardPage';
import EvaluationPage from './pages/EvaluationPage';
import SettingsPage from './pages/SettingsPage';

const NAV_ITEMS = [
  { id: 'chat', label: 'Chat & Citations', icon: MessageSquare },
  { id: 'documents', label: 'Documents', icon: Files },
  { id: 'dashboard', label: 'Hardware & Admin', icon: Cpu },
  { id: 'evaluation', label: 'Evaluation', icon: BarChart3 },
  { id: 'settings', label: 'Settings & Models', icon: Settings },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('chat');
  const [telemetry, setTelemetry] = useState(null);

  const fetchTelemetry = async () => {
    try {
      const res = await api.getHardwareStatus();
      setTelemetry(res.telemetry);
    } catch {
      // backend might still be starting up
    }
  };

  useEffect(() => {
    fetchTelemetry();
    const timer = setInterval(fetchTelemetry, 10000);
    return () => clearInterval(timer);
  }, []);

  const llm = telemetry?.models?.llm;
  const emb = telemetry?.models?.embedding;
  const hw = telemetry?.hardware;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-slate-950 text-slate-100">
      {/* Top Status Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/90 px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-600/20 border border-cyan-500/40 text-cyan-400">
            <Shield className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-bold text-white">
              {telemetry?.app_name || 'Local High-Accuracy RAG'}
            </div>
            <div className="text-[11px] text-slate-400">
              100% Offline Local Inference · Hybrid Dense + BM25 + Cross-Encoder
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          <span className="rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-slate-300">
            Mode: <strong className="uppercase text-cyan-300">{telemetry?.execution_mode || 'auto'}</strong>
          </span>
          <span className="rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-slate-300">
            LLM: <strong className={llm?.status === 'ready' ? 'text-emerald-300' : 'text-amber-300'}>
              {llm ? `${llm.device} (${llm.status})` : 'checking'}
            </strong>
          </span>
          <span className="rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-slate-300">
            Embeddings: <strong className="text-cyan-300">{emb?.device || '...'}</strong>
          </span>
          <span className="rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-slate-300">
            RAM: <strong>{hw ? `${hw.ram_utilization_pct}%` : '...'}</strong>
          </span>
        </div>
      </header>

      {/* Main Content Shell */}
      <div className="flex flex-1 overflow-hidden">
        <nav className="flex w-52 shrink-0 flex-col border-r border-slate-800 bg-slate-900/50 p-2.5 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition ${
                  active
                    ? 'bg-cyan-600/20 text-cyan-300 border border-cyan-500/30'
                    : 'text-slate-300 hover:bg-slate-800/70 hover:text-white'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <main className="flex-1 overflow-hidden bg-slate-950">
          {activeTab === 'chat' && <ChatPage />}
          {activeTab === 'documents' && <DocumentsPage />}
          {activeTab === 'dashboard' && <DashboardPage onStatusUpdate={setTelemetry} />}
          {activeTab === 'evaluation' && <EvaluationPage />}
          {activeTab === 'settings' && <SettingsPage onChanged={fetchTelemetry} />}
        </main>
      </div>
    </div>
  );
}

