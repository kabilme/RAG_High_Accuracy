import React, { useEffect, useState } from 'react';
import {
  Upload,
  Search,
  RefreshCw,
  Trash2,
  Eye,
  FileText,
  AlertCircle,
  CheckCircle2,
  Clock,
  ScanText,
} from 'lucide-react';
import { api } from '../services/api';
import DocumentPreviewModal from '../components/DocumentPreviewModal';

export default function DocumentsPage() {
  const [documents, setDocuments] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [search, setSearch] = useState('');
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [dragOver, setDragOver] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [previewDocId, setPreviewDocId] = useState(null);

  const refresh = async (query = search) => {
    try {
      const res = await api.listDocuments(query);
      setDocuments(res.documents || []);
      setJobs(res.jobs || []);
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    refresh();
  }, []);

  // Poll active background jobs every 1.5s while any job is queued/processing
  useEffect(() => {
    const hasActive = jobs.some((j) => j.status === 'queued' || j.status === 'processing');
    if (!hasActive) return;
    const timer = setInterval(() => refresh(), 1500);
    return () => clearInterval(timer);
  }, [jobs]);

  const handleFiles = async (fileList) => {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    setError('');
    setMessage('');
    setUploading(true);
    setUploadPct(0);
    try {
      const res = await api.uploadDocuments(files, setUploadPct);
      const dupCount = (res.uploaded || []).filter((u) => u.duplicate).length;
      const errCount = (res.errors || []).length;
      setMessage(
        `Submitted ${res.uploaded?.length || 0} file(s)` +
          (dupCount ? ` (${dupCount} unchanged duplicate skipped)` : '') +
          (errCount ? ` · ${errCount} error(s): ${res.errors.map((e) => `${e.filename}: ${e.error}`).join('; ')}` : '')
      );
      await refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId) => {
    setError('');
    await api.deleteDocument(docId);
    await refresh();
  };

  const handleReindex = async (docId) => {
    setError('');
    await api.reindexDocument(docId);
    await refresh();
  };

  const handleReindexAll = async () => {
    setError('');
    setMessage('Re-indexing all documents...');
    try {
      const res = await api.reindexAll();
      setMessage(`Re-indexed ${res.reindexed} document(s) (${res.failed} failed).`);
      await refresh();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="h-full overflow-y-auto p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">Document Knowledge Base</h1>
          <p className="text-xs text-slate-400">
            Supports PDF (with scanned OCR fallback), DOCX, DOC, TXT, Markdown, CSV, XLSX, PPTX, HTML, and JSON.
          </p>
        </div>
        <button
          onClick={handleReindexAll}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          <RefreshCw className="h-3.5 w-3.5" /> Re-index All
        </button>
      </div>

      {/* Drag and Drop Upload */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          handleFiles(e.dataTransfer.files);
        }}
        className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition ${
          dragOver
            ? 'border-cyan-400 bg-cyan-500/10'
            : 'border-slate-700 bg-slate-900/50 hover:border-slate-600'
        }`}
      >
        <Upload className="mb-2 h-8 w-8 text-cyan-400" />
        <p className="text-sm font-medium text-slate-200">
          Drag & drop multiple documents here, or select files from your computer
        </p>
        <p className="mt-1 text-xs text-slate-400">
          Files remain strictly on local storage and are never transmitted externally.
        </p>
        <label className="mt-4 cursor-pointer rounded-lg bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500">
          Select Files
          <input
            type="file"
            multiple
            className="hidden"
            onChange={(e) => handleFiles(e.target.files)}
          />
        </label>

        {uploading && (
          <div className="mt-4 w-full max-w-md">
            <div className="mb-1 flex justify-between text-xs text-cyan-300">
              <span>Uploading...</span>
              <span>{uploadPct}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div className="h-full bg-cyan-500 transition-all" style={{ width: `${uploadPct}%` }} />
            </div>
          </div>
        )}
      </div>

      {message && (
        <div className="rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-4 py-2.5 text-xs text-cyan-200">
          {message}
        </div>
      )}
      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Active / Recent Ingestion Jobs */}
      {jobs.some((j) => j.status === 'queued' || j.status === 'processing') && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Active Ingestion Progress
          </h3>
          {jobs
            .filter((j) => j.status === 'queued' || j.status === 'processing')
            .map((job) => (
              <div key={job.job_id} className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-slate-200">
                    {job.filename} · <span className="text-cyan-400">{job.stage}</span>
                  </span>
                  <span className="text-slate-400">{job.progress_pct}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full bg-cyan-500 transition-all"
                    style={{ width: `${job.progress_pct}%` }}
                  />
                </div>
                <p className="text-[11px] text-slate-400">{job.message}</p>
              </div>
            ))}
        </div>
      )}

      {/* Search & Document Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70">
        <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
          <div className="relative w-72">
            <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
            <input
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                refresh(e.target.value);
              }}
              placeholder="Search documents by name or type..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
            />
          </div>
          <span className="text-xs text-slate-400">{documents.length} document(s)</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400 uppercase">
              <tr>
                <th className="px-4 py-2.5">Document</th>
                <th className="px-4 py-2.5">Type</th>
                <th className="px-4 py-2.5">Pages</th>
                <th className="px-4 py-2.5">Chunks</th>
                <th className="px-4 py-2.5">Status</th>
                <th className="px-4 py-2.5 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {documents.map((doc) => (
                <tr key={doc.document_id} className="hover:bg-slate-800/30">
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2 font-medium text-slate-100">
                      <FileText className="h-4 w-4 text-cyan-400" />
                      <span>{doc.filename}</span>
                      {doc.ocr_used && (
                        <span className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                          <ScanText className="h-3 w-3" /> OCR
                        </span>
                      )}
                    </div>
                    {doc.processing_error && (
                      <div className="mt-1 text-[11px] text-rose-300">{doc.processing_error}</div>
                    )}
                  </td>
                  <td className="px-4 py-3 uppercase text-slate-300">{doc.file_type}</td>
                  <td className="px-4 py-3 text-slate-300">{doc.page_count}</td>
                  <td className="px-4 py-3 text-slate-300">{doc.chunk_count}</td>
                  <td className="px-4 py-3">
                    {doc.processing_status === 'completed' && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                        <CheckCircle2 className="h-3 w-3" /> Indexed
                      </span>
                    )}
                    {doc.processing_status === 'warning' && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2 py-0.5 text-amber-300">
                        <AlertCircle className="h-3 w-3" /> Partial/Warning
                      </span>
                    )}
                    {(doc.processing_status === 'queued' || doc.processing_status === 'processing') && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-cyan-500/15 px-2 py-0.5 text-cyan-300">
                        <Clock className="h-3 w-3" /> {doc.processing_status}
                      </span>
                    )}
                    {doc.processing_status === 'failed' && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2 py-0.5 text-rose-300">
                        <AlertCircle className="h-3 w-3" /> Failed
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-3 text-right">
                    <div className="inline-flex items-center gap-1.5">
                      <button
                        onClick={() => setPreviewDocId(doc.document_id)}
                        className="rounded border border-slate-700 bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700 hover:text-white"
                        title="Preview extracted text"
                      >
                        <Eye className="h-3.5 w-3.5" />
                      </button>
                      <button
                        onClick={() => handleReindex(doc.document_id)}
                        className="rounded border border-slate-700 bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700 hover:text-white"
                        title="Re-index document"
                      >
                        <RefreshCw className="h-3.5 w-3.5" />
                      </button>
                      <button
                        onClick={() => handleDelete(doc.document_id)}
                        className="rounded border border-slate-700 bg-slate-800 p-1.5 text-rose-300 hover:bg-rose-500/20"
                        title="Delete document and all indexes"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
              {documents.length === 0 && (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
                    No documents uploaded yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {previewDocId && (
        <DocumentPreviewModal docId={previewDocId} onClose={() => setPreviewDocId(null)} />
      )}
    </div>
  );
}

