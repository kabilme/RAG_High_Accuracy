import React, { useEffect, useState } from 'react';
import { Play, Plus, Trash2, BarChart3, Cpu, Sparkles } from 'lucide-react';
import { api } from '../services/api';

const CATEGORIES = [
  'exact_factual',
  'semantic',
  'technical_terminology',
  'numerical',
  'dates',
  'tables',
  'multiple_documents',
  'conflicting_documents',
  'insufficient_evidence',
  'multiple_paragraphs',
  'follow_up',
  'misspellings',
  'multi_section',
];

export default function EvaluationPage() {
  const [cases, setCases] = useState([]);
  const [reports, setReports] = useState([]);
  const [benchmarks, setBenchmarks] = useState([]);
  const [runningEval, setRunningEval] = useState(false);
  const [runningBench, setRunningBench] = useState(false);
  const [error, setError] = useState('');

  const [form, setForm] = useState({
    question: '',
    expected_answer: '',
    expected_document: '',
    expected_page_or_section: '',
    relevant_supporting_text: '',
    category: 'exact_factual',
    expect_insufficient_evidence: false,
  });

  const loadAll = async () => {
    try {
      const [cRes, rRes, bRes] = await Promise.all([
        api.listTestCases(),
        api.listEvaluationReports(),
        api.listBenchmarks(),
      ]);
      setCases(cRes.cases || []);
      setReports(rRes.reports || []);
      setBenchmarks(bRes.benchmarks || []);
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleAddCase = async (e) => {
    e.preventDefault();
    if (!form.question.trim()) return;
    setError('');
    await api.saveTestCase(form);
    setForm({
      question: '',
      expected_answer: '',
      expected_document: '',
      expected_page_or_section: '',
      relevant_supporting_text: '',
      category: 'exact_factual',
      expect_insufficient_evidence: false,
    });
    await loadAll();
  };

  const handleRunEval = async () => {
    setRunningEval(true);
    setError('');
    try {
      await api.runEvaluation();
      await loadAll();
    } catch (err) {
      setError(err.message);
    } finally {
      setRunningEval(false);
    }
  };

  const handleRunBench = async () => {
    setRunningBench(true);
    setError('');
    try {
      await api.runBenchmark();
      await loadAll();
    } catch (err) {
      setError(err.message);
    } finally {
      setRunningBench(false);
    }
  };

  const latestReport = reports[0];

  return (
    <div className="h-full overflow-y-auto p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">Accuracy Evaluation & Hardware Benchmarks</h1>
          <p className="text-xs text-slate-400">
            Measure Recall@K, Precision@K, MRR, MAP, NDCG, faithfulness, citation accuracy, hallucination rate, and GPU/CPU throughput.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            onClick={async () => {
              await api.seedDefaultCases();
              await loadAll();
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            <Sparkles className="h-3.5 w-3.5 text-amber-400" /> Seed Starter Cases
          </button>
          <button
            disabled={runningEval || cases.length === 0}
            onClick={handleRunEval}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" /> {runningEval ? 'Evaluating...' : 'Run Accuracy Eval'}
          </button>
          <button
            disabled={runningBench}
            onClick={handleRunBench}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
          >
            <Cpu className="h-3.5 w-3.5" /> {runningBench ? 'Benchmarking...' : 'Run Hardware Benchmark'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Latest Report Summary */}
      {latestReport && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-white">
              <BarChart3 className="h-4 w-4 text-cyan-400" />
              Latest Evaluation ({latestReport.report_id}) · {latestReport.total_cases} cases · Mode: {latestReport.hardware_mode}
            </div>
            <span className="text-xs text-slate-400">
              Avg Latency: {latestReport.avg_latency_ms} ms · LLM: {latestReport.llm_device} · Emb: {latestReport.embedding_device}
            </span>
          </div>

          <div className="grid gap-3 md:grid-cols-2">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <div className="mb-2 text-xs font-semibold uppercase text-cyan-300">Retrieval Metrics</div>
              <div className="grid grid-cols-5 gap-2 text-center text-xs">
                {Object.entries(latestReport.retrieval_summary || {}).map(([k, v]) => (
                  <div key={k} className="rounded bg-slate-900 p-2">
                    <div className="text-[10px] uppercase text-slate-400">{k}</div>
                    <div className="mt-1 font-bold text-white">{(v * 100).toFixed(1)}%</div>
                  </div>
                ))}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <div className="mb-2 text-xs font-semibold uppercase text-emerald-300">Generation & Grounding</div>
              <div className="grid grid-cols-4 gap-2 text-center text-xs">
                {Object.entries(latestReport.generation_summary || {}).map(([k, v]) => (
                  <div key={k} className="rounded bg-slate-900 p-2">
                    <div className="truncate text-[10px] uppercase text-slate-400" title={k}>{k.replace(/_/g, ' ')}</div>
                    <div className="mt-1 font-bold text-white">{(v * 100).toFixed(1)}%</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Benchmarks Table */}
      {benchmarks.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Hardware Benchmark History
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400 uppercase">
                <tr>
                  <th className="py-2 pr-3">Mode</th>
                  <th className="py-2 pr-3">LLM Speed (dev)</th>
                  <th className="py-2 pr-3">TTFT</th>
                  <th className="py-2 pr-3">Embedding Rate</th>
                  <th className="py-2 pr-3">Rerank Rate</th>
                  <th className="py-2 pr-3">E2E Latency</th>
                  <th className="py-2">RAM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {benchmarks.slice(0, 6).map((b) => (
                  <tr key={b.benchmark_id}>
                    <td className="py-2 pr-3 font-medium text-cyan-300">{b.hardware_mode}</td>
                    <td className="py-2 pr-3 text-white">{b.llm_tokens_per_sec} tok/s ({b.llm_device})</td>
                    <td className="py-2 pr-3 text-slate-300">{b.llm_ttft_ms} ms</td>
                    <td className="py-2 pr-3 text-slate-300">{b.embedding_docs_per_sec} docs/s ({b.embedding_device})</td>
                    <td className="py-2 pr-3 text-slate-300">{b.rerank_pairs_per_sec} pairs/s ({b.reranker_device})</td>
                    <td className="py-2 pr-3 text-slate-300">{b.end_to_end_query_latency_ms} ms</td>
                    <td className="py-2 text-slate-300">{(b.ram_used_mb / 1024).toFixed(1)} GB</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Test Case Builder + List */}
      <div className="grid gap-6 lg:grid-cols-2">
        <form onSubmit={handleAddCase} className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Add Evaluation Test Case
          </h3>
          <input
            required
            value={form.question}
            onChange={(e) => setForm({ ...form, question: e.target.value })}
            placeholder="Test question"
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
          />
          <textarea
            rows={2}
            value={form.expected_answer}
            onChange={(e) => setForm({ ...form, expected_answer: e.target.value })}
            placeholder="Expected answer"
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
          />
          <div className="grid grid-cols-2 gap-2">
            <input
              value={form.expected_document}
              onChange={(e) => setForm({ ...form, expected_document: e.target.value })}
              placeholder="Expected filename (optional)"
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
            />
            <input
              value={form.expected_page_or_section}
              onChange={(e) => setForm({ ...form, expected_page_or_section: e.target.value })}
              placeholder="Expected page or section"
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
            />
          </div>
          <input
            value={form.relevant_supporting_text}
            onChange={(e) => setForm({ ...form, relevant_supporting_text: e.target.value })}
            placeholder="Supporting passage snippet"
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
          />
          <div className="flex flex-wrap items-center justify-between gap-2">
            <select
              value={form.category}
              onChange={(e) => setForm({ ...form, category: e.target.value })}
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white"
            >
              {CATEGORIES.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={form.expect_insufficient_evidence}
                onChange={(e) => setForm({ ...form, expect_insufficient_evidence: e.target.checked })}
              />
              Expect Insufficient Evidence
            </label>
            <button
              type="submit"
              className="inline-flex items-center gap-1 rounded-lg bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500"
            >
              <Plus className="h-3.5 w-3.5" /> Add Case
            </button>
          </div>
        </form>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Saved Test Cases ({cases.length})
          </h3>
          <div className="max-h-72 space-y-2 overflow-y-auto">
            {cases.map((tc) => (
              <div key={tc.case_id} className="flex items-start justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs">
                <div>
                  <div className="font-medium text-white">{tc.question}</div>
                  <div className="mt-1 text-[11px] text-slate-400">
                    Category: <span className="text-cyan-300">{tc.category}</span>
                    {tc.expected_document ? ` · Doc: ${tc.expected_document}` : ''}
                    {tc.expect_insufficient_evidence ? ' · Expects Refusal' : ''}
                  </div>
                </div>
                <button
                  onClick={async () => {
                    await api.deleteTestCase(tc.case_id);
                    await loadAll();
                  }}
                  className="text-slate-500 hover:text-rose-400"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
            {cases.length === 0 && (
              <p className="text-xs text-slate-500">Add test cases or click "Seed Starter Cases".</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

