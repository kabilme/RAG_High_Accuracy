import React, { useEffect, useState } from 'react';
import { ExternalLink, FileText, X, ScanText } from 'lucide-react';
import { api } from '../services/api';

export default function DocumentPreviewModal({ docId, initialPage = 1, highlightExcerpt = '', onClose }) {
  const [data, setData] = useState(null);
  const [selectedPage, setSelectedPage] = useState(initialPage || 1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!docId) return;
    setLoading(true);
    setError('');
    api
      .previewDocument(docId, initialPage)
      .then((res) => {
        setData(res);
        setSelectedPage(initialPage || 1);
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [docId, initialPage]);

  if (!docId) return null;

  const pages = data?.preview?.pages || [];
  const activePageObj = pages.find((p) => p.page_number === selectedPage) || pages[0];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="flex max-h-[88vh] w-full max-w-4xl flex-col overflow-hidden rounded-xl border border-slate-700 bg-slate-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-3">
            <FileText className="h-5 w-5 text-cyan-400" />
            <div>
              <h3 className="font-semibold text-slate-100">
                {data?.document?.filename || 'Document Preview'}
              </h3>
              {data?.document && (
                <p className="text-xs text-slate-400">
                  Format: {data.document.file_type.toUpperCase()} · Pages: {data.document.page_count} · Chunks: {data.document.chunk_count}
                  {data.document.ocr_used && (
                    <span className="ml-2 inline-flex items-center gap-1 rounded bg-amber-500/20 px-1.5 py-0.5 text-amber-300">
                      <ScanText className="h-3 w-3" />
                      OCR {data.document.ocr_confidence ? `(${Math.round(data.document.ocr_confidence * 100)}%)` : ''}
                    </span>
                  )}
                </p>
              )}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <a
              href={api.getDocumentFileUrl(docId)}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              <ExternalLink className="h-3.5 w-3.5" /> Open Original File
            </a>
            <button
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
              aria-label="Close preview"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        <div className="flex flex-1 overflow-hidden">
          {pages.length > 0 && (
            <div className="w-40 shrink-0 overflow-y-auto border-r border-slate-800 bg-slate-950/60 p-2">
              <div className="mb-2 px-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Pages ({pages.length})
              </div>
              {pages.map((p) => (
                <button
                  key={p.page_number}
                  onClick={() => setSelectedPage(p.page_number)}
                  className={`mb-1 flex w-full items-center justify-between rounded-md px-2.5 py-1.5 text-left text-xs ${
                    (activePageObj?.page_number || 1) === p.page_number
                      ? 'bg-cyan-600/25 font-semibold text-cyan-300'
                      : 'text-slate-300 hover:bg-slate-800'
                  }`}
                >
                  <span>Page {p.page_number}</span>
                  {p.blocks?.some((b) => b.ocr_used) && (
                    <span className="text-[10px] text-amber-400">OCR</span>
                  )}
                </button>
              ))}
            </div>
          )}

          <div className="flex-1 overflow-y-auto p-5">
            {loading && <p className="text-sm text-slate-400">Loading document preview...</p>}
            {error && <p className="rounded-lg bg-red-500/15 p-3 text-sm text-red-300">{error}</p>}

            {highlightExcerpt && (
              <div className="mb-4 rounded-lg border border-cyan-500/40 bg-cyan-500/10 p-3">
                <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-cyan-300">
                  Cited Evidence Excerpt
                </div>
                <p className="whitespace-pre-wrap text-sm text-slate-200">{highlightExcerpt}</p>
              </div>
            )}

            {!loading && !error && activePageObj && (
              <div className="space-y-4">
                {activePageObj.blocks.map((blk, i) => (
                  <div key={i} className="rounded-lg border border-slate-800 bg-slate-950/70 p-4">
                    {(blk.section || blk.heading) && (
                      <div className="mb-2 flex items-center justify-between text-xs text-cyan-400">
                        <span className="font-semibold">{blk.section || blk.heading}</span>
                        {blk.block_type && (
                          <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] uppercase text-slate-300">
                            {blk.block_type}
                          </span>
                        )}
                      </div>
                    )}
                    <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-slate-200">
                      {blk.text}
                    </pre>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

