import React, { useState } from 'react';
import { ChevronDown, ChevronRight, Layers, AlertTriangle } from 'lucide-react';

export default function RetrievalInspector({ inspection }) {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState('final');

  if (!inspection) return null;

  const tabs = [
    { id: 'final', label: `Selected Context (${inspection.final_context_chunks?.length || 0})`, items: inspection.final_context_chunks },
    { id: 'rerank', label: `Reranked (${inspection.reranked_results?.length || 0})`, items: inspection.reranked_results },
    { id: 'rrf', label: `RRF Fusion (${inspection.rrf_results?.length || 0})`, items: inspection.rrf_results },
    { id: 'dense', label: `Dense (${inspection.dense_results?.length || 0})`, items: inspection.dense_results },
    { id: 'bm25', label: `BM25 (${inspection.bm25_results?.length || 0})`, items: inspection.bm25_results },
  ];

  const activeTab = tabs.find((t) => t.id === tab) || tabs[0];

  return (
    <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950/80 text-xs">
      <button
        onClick={() => setOpen(!open)}
        className="flex w-full items-center justify-between px-3 py-2 text-left text-slate-300 hover:bg-slate-900"
      >
        <span className="flex items-center gap-2 font-medium">
          {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          <Layers className="h-3.5 w-3.5 text-cyan-400" />
          Retrieval Inspection · Retrieval {inspection.retrieval_duration_ms} ms · Rerank {inspection.rerank_duration_ms} ms
          {!inspection.evidence_sufficient && (
            <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
              Insufficient Evidence
            </span>
          )}
          {inspection.conflict_detected && (
            <span className="inline-flex items-center gap-1 rounded bg-rose-500/20 px-1.5 py-0.5 text-[10px] text-rose-300">
              <AlertTriangle className="h-3 w-3" /> Source Conflict Detected
            </span>
          )}
        </span>
      </button>

      {open && (
        <div className="border-t border-slate-800 p-3 space-y-3">
          <div className="grid gap-2 md:grid-cols-2">
            <div className="rounded border border-slate-800 bg-slate-900/70 p-2">
              <div className="text-[10px] uppercase text-slate-400">Original Query</div>
              <div className="text-slate-200">{inspection.original_query}</div>
            </div>
            <div className="rounded border border-slate-800 bg-slate-900/70 p-2">
              <div className="text-[10px] uppercase text-slate-400">Processed Query</div>
              <div className="text-slate-200">{inspection.processed_query}</div>
            </div>
          </div>

          {inspection.keywords?.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[10px] uppercase text-slate-400">Keywords:</span>
              {inspection.keywords.map((kw, idx) => (
                <span key={idx} className="rounded bg-slate-800 px-1.5 py-0.5 text-[11px] text-cyan-300">
                  {kw}
                </span>
              ))}
            </div>
          )}

          <div className="flex flex-wrap gap-1 border-b border-slate-800 pb-2">
            {tabs.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`rounded px-2.5 py-1 font-medium ${
                  tab === t.id
                    ? 'bg-cyan-600/30 text-cyan-300'
                    : 'bg-slate-900 text-slate-400 hover:text-slate-200'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div className="max-h-72 space-y-2 overflow-y-auto">
            {(activeTab.items || []).length === 0 ? (
              <p className="text-slate-500">No chunks in this stage.</p>
            ) : (
              activeTab.items.map((item, idx) => (
                <div key={idx} className="rounded border border-slate-800 bg-slate-900/60 p-2.5">
                  <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <span className="font-semibold text-cyan-300">
                      #{idx + 1} · {item.filename} (Page {item.page_number})
                      {item.section ? ` · ${item.section}` : ''}
                    </span>
                    <div className="flex flex-wrap gap-2 text-slate-400">
                      {item.dense_score != null && <span>Dense: {item.dense_score}</span>}
                      {item.bm25_score != null && <span>BM25: {item.bm25_score}</span>}
                      <span>RRF: {item.rrf_score}</span>
                      {item.rerank_score != null && (
                        <span className="font-semibold text-emerald-300">
                          Rerank: {item.rerank_score}
                        </span>
                      )}
                    </div>
                  </div>
                  <p className="line-clamp-4 whitespace-pre-wrap text-slate-300">{item.text}</p>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
}

