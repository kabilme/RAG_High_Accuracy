import React, { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Send,
  Square,
  Plus,
  Trash2,
  Copy,
  Check,
  ThumbsUp,
  ThumbsDown,
  FileText,
  Eraser,
  ShieldCheck,
  Filter,
} from 'lucide-react';
import { api } from '../services/api';
import RetrievalInspector from '../components/RetrievalInspector';
import DocumentPreviewModal from '../components/DocumentPreviewModal';

export default function ChatPage() {
  const [conversations, setConversations] = useState([]);
  const [activeConvId, setActiveConvId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [showFilters, setShowFilters] = useState(false);

  const [input, setInput] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [streamId, setStreamId] = useState(null);
  const [copiedId, setCopiedId] = useState(null);
  const [previewState, setPreviewState] = useState(null);
  const [error, setError] = useState('');

  const abortRef = useRef(null);
  const bottomRef = useRef(null);

  const loadConversations = async () => {
    try {
      const res = await api.listConversations();
      setConversations(res.conversations || []);
      if (!activeConvId && res.conversations?.length > 0) {
        setActiveConvId(res.conversations[0].conversation_id);
      }
    } catch (err) {
      setError(err.message);
    }
  };

  const loadDocuments = async () => {
    try {
      const res = await api.listDocuments();
      setDocuments((res.documents || []).filter((d) => d.indexing_status === 'indexed'));
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadConversations();
    loadDocuments();
  }, []);

  useEffect(() => {
    if (!activeConvId) {
      setMessages([]);
      return;
    }
    api
      .getMessages(activeConvId)
      .then((res) => setMessages(res.messages || []))
      .catch((err) => setError(err.message));
  }, [activeConvId]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streaming]);

  const handleNewConversation = async () => {
    try {
      const res = await api.createConversation('New Conversation');
      setConversations((prev) => [res.conversation, ...prev]);
      setActiveConvId(res.conversation.conversation_id);
      setMessages([]);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleClearConversation = async () => {
    if (!activeConvId) return;
    await api.clearConversation(activeConvId);
    setMessages([]);
  };

  const handleDeleteConversation = async (convId) => {
    await api.deleteConversation(convId);
    const remaining = conversations.filter((c) => c.conversation_id !== convId);
    setConversations(remaining);
    if (activeConvId === convId) {
      setActiveConvId(remaining[0]?.conversation_id || null);
    }
  };

  const handleStop = async () => {
    if (streamId) {
      try {
        await api.stopGeneration(streamId);
      } catch {
        // ignore
      }
    }
    abortRef.current?.abort();
    setStreaming(false);
  };

  const handleSend = async (e) => {
    e?.preventDefault();
    const query = input.trim();
    if (!query || streaming) return;

    setError('');
    setInput('');
    setStreaming(true);

    const tempUserMsg = {
      message_id: `tmp_u_${Date.now()}`,
      role: 'user',
      content: query,
      sources: [],
    };
    const tempAsstId = `tmp_a_${Date.now()}`;
    const tempAsstMsg = {
      message_id: tempAsstId,
      role: 'assistant',
      content: '',
      sources: [],
      inspection: null,
      validation_summary: null,
    };

    setMessages((prev) => [...prev, tempUserMsg, tempAsstMsg]);
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await api.streamChat(
        {
          conversation_id: activeConvId,
          query,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
          stream: true,
          include_inspection: true,
        },
        {
          onMeta: (meta) => {
            if (meta.stream_id) setStreamId(meta.stream_id);
            if (meta.conversation_id && meta.conversation_id !== activeConvId) {
              setActiveConvId(meta.conversation_id);
            }
          },
          onInspection: (inspection) => {
            setMessages((prev) =>
              prev.map((m) => (m.message_id === tempAsstId ? { ...m, inspection } : m))
            );
          },
          onToken: (tok) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.message_id === tempAsstId ? { ...m, content: m.content + tok } : m
              )
            );
          },
          onFinal: (fin) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.message_id === tempAsstId
                  ? {
                      ...m,
                      message_id: fin.message_id || tempAsstId,
                      content: fin.answer,
                      sources: fin.sources || [],
                      inspection: fin.inspection || m.inspection,
                      validation_summary: fin.validation || null,
                    }
                  : m
              )
            );
            loadConversations();
          },
          onError: (errMsg) => {
            setError(errMsg);
          },
        },
        controller.signal
      );
    } catch (err) {
      if (err.name !== 'AbortError') {
        setError(err.message);
      }
    } finally {
      setStreaming(false);
      setStreamId(null);
      abortRef.current = null;
    }
  };

  const handleCopy = (msg) => {
    navigator.clipboard.writeText(msg.content);
    setCopiedId(msg.message_id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const handleFeedback = async (msgId, val) => {
    if (msgId.startsWith('tmp_')) return;
    await api.sendFeedback(msgId, val);
    setMessages((prev) =>
      prev.map((m) => (m.message_id === msgId ? { ...m, feedback: val } : m))
    );
  };

  const toggleDocFilter = (docId) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  return (
    <div className="flex h-full overflow-hidden">
      {/* Conversation Sidebar */}
      <aside className="flex w-64 shrink-0 flex-col border-r border-slate-800 bg-slate-900/60">
        <div className="flex items-center justify-between border-b border-slate-800 p-3">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Conversations
          </span>
          <button
            onClick={handleNewConversation}
            className="inline-flex items-center gap-1 rounded-md bg-cyan-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-cyan-500"
          >
            <Plus className="h-3.5 w-3.5" /> New
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {conversations.map((c) => (
            <div
              key={c.conversation_id}
              onClick={() => setActiveConvId(c.conversation_id)}
              className={`group flex cursor-pointer items-center justify-between rounded-lg px-2.5 py-2 text-xs ${
                activeConvId === c.conversation_id
                  ? 'bg-slate-800 text-white'
                  : 'text-slate-300 hover:bg-slate-800/50'
              }`}
            >
              <span className="truncate pr-2">{c.title || 'Untitled Chat'}</span>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  handleDeleteConversation(c.conversation_id);
                }}
                className="hidden text-slate-400 hover:text-rose-400 group-hover:block"
                title="Delete conversation"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
          {conversations.length === 0 && (
            <p className="p-2 text-xs text-slate-500">Ask a question to start a conversation.</p>
          )}
        </div>
      </aside>

      {/* Main Chat Thread */}
      <div className="flex flex-1 flex-col overflow-hidden">
        {/* Top bar */}
        <div className="flex items-center justify-between border-b border-slate-800 bg-slate-900/40 px-5 py-2.5">
          <div className="flex items-center gap-2 text-xs text-slate-300">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <span>Grounded Local RAG · Verified Citations Only · Zero External Transmission</span>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setShowFilters(!showFilters)}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs ${
                selectedDocIds.length > 0
                  ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                  : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'
              }`}
            >
              <Filter className="h-3.5 w-3.5" />
              Scope {selectedDocIds.length > 0 ? `(${selectedDocIds.length})` : 'All Docs'}
            </button>
            {activeConvId && (
              <button
                onClick={handleClearConversation}
                className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-700"
              >
                <Eraser className="h-3.5 w-3.5" /> Clear History
              </button>
            )}
          </div>
        </div>

        {showFilters && (
          <div className="border-b border-slate-800 bg-slate-900/70 px-5 py-2.5">
            <div className="mb-1.5 flex items-center justify-between text-xs text-slate-400">
              <span>Filter retrieval to specific indexed documents:</span>
              {selectedDocIds.length > 0 && (
                <button
                  onClick={() => setSelectedDocIds([])}
                  className="text-cyan-400 hover:underline"
                >
                  Reset filter
                </button>
              )}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {documents.length === 0 ? (
                <span className="text-xs text-slate-500">No indexed documents yet.</span>
              ) : (
                documents.map((d) => (
                  <button
                    key={d.document_id}
                    onClick={() => toggleDocFilter(d.document_id)}
                    className={`rounded-md border px-2 py-1 text-xs ${
                      selectedDocIds.includes(d.document_id)
                        ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200'
                        : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'
                    }`}
                  >
                    {d.filename}
                  </button>
                ))
              )}
            </div>
          </div>
        )}

        {error && (
          <div className="mx-5 mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs text-rose-300">
            {error}
          </div>
        )}

        {/* Messages */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5">
          {messages.length === 0 && (
            <div className="mx-auto mt-12 max-w-xl rounded-xl border border-slate-800 bg-slate-900/60 p-6 text-center">
              <h2 className="text-lg font-semibold text-white">Local Grounded Q&A</h2>
              <p className="mt-2 text-sm text-slate-400">
                Upload PDF, DOCX, XLSX, PPTX, Markdown, CSV, HTML, JSON, or TXT files in Documents, then ask factual, numerical, table, or multi-document questions with verifiable page citations.
              </p>
            </div>
          )}

          {messages.map((msg) => (
            <div
              key={msg.message_id}
              className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
            >
              <div
                className={`max-w-4xl rounded-xl px-4 py-3 ${
                  msg.role === 'user'
                    ? 'bg-cyan-600/25 border border-cyan-500/30 text-slate-100'
                    : 'w-full bg-slate-900/90 border border-slate-800 text-slate-200'
                }`}
              >
                {msg.role === 'user' ? (
                  <p className="whitespace-pre-wrap text-sm">{msg.content}</p>
                ) : (
                  <div>
                    <div className="rag-markdown text-sm">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {msg.content || (streaming ? '_Retrieving evidence and generating response..._' : '')}
                      </ReactMarkdown>
                    </div>

                    {/* Verified Source Citations */}
                    {msg.sources?.length > 0 && (
                      <div className="mt-3 border-t border-slate-800 pt-2.5">
                        <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                          Verified Sources ({msg.sources.length})
                        </div>
                        <div className="flex flex-wrap gap-2">
                          {msg.sources.map((src) => (
                            <button
                              key={`${src.chunk_id}-${src.citation_id}`}
                              onClick={() =>
                                setPreviewState({
                                  docId: src.document_id,
                                  page: src.page_number,
                                  excerpt: src.excerpt,
                                })
                              }
                              className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800/90 px-2.5 py-1 text-xs text-cyan-300 hover:border-cyan-500/50 hover:bg-slate-800"
                              title={src.excerpt}
                            >
                              <FileText className="h-3.5 w-3.5 shrink-0" />
                              <span>
                                {src.filename} · p.{src.page_number}
                                {src.section ? ` · ${src.section}` : ''}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Action bar & verification warnings (no fabricated confidence %) */}
                    <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2 text-xs text-slate-400">
                      <div className="flex items-center gap-2">
                        <button
                          onClick={() => handleCopy(msg)}
                          className="inline-flex items-center gap-1 rounded px-2 py-1 hover:bg-slate-800 hover:text-slate-200"
                        >
                          {copiedId === msg.message_id ? (
                            <Check className="h-3.5 w-3.5 text-emerald-400" />
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                          {copiedId === msg.message_id ? 'Copied' : 'Copy'}
                        </button>
                        <button
                          onClick={() => handleFeedback(msg.message_id, 1)}
                          className={`rounded p-1 hover:bg-slate-800 ${
                            msg.feedback === 1 ? 'text-emerald-400' : ''
                          }`}
                          title="Helpful"
                        >
                          <ThumbsUp className="h-3.5 w-3.5" />
                        </button>
                        <button
                          onClick={() => handleFeedback(msg.message_id, -1)}
                          className={`rounded p-1 hover:bg-slate-800 ${
                            msg.feedback === -1 ? 'text-rose-400' : ''
                          }`}
                          title="Inaccurate"
                        >
                          <ThumbsDown className="h-3.5 w-3.5" />
                        </button>
                      </div>

                      {msg.validation_summary && (
                        <div className="flex flex-wrap items-center gap-2 text-[11px]">
                          {msg.validation_summary.warning && (
                            <span className="rounded bg-amber-500/15 px-2 py-0.5 text-amber-300">
                              {msg.validation_summary.warning}
                            </span>
                          )}
                          <span className="text-slate-500">
                            {msg.validation_summary.model_used} · {msg.validation_summary.total_duration_ms} ms
                          </span>
                        </div>
                      )}
                    </div>

                    <RetrievalInspector inspection={msg.inspection} />
                  </div>
                )}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        {/* Input box */}
        <form onSubmit={handleSend} className="border-t border-slate-800 bg-slate-900/60 p-4">
          <div className="mx-auto flex max-w-4xl items-end gap-2">
            <textarea
              rows={2}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                }
              }}
              placeholder="Ask a question grounded in your indexed local documents..."
              className="flex-1 resize-none rounded-xl border border-slate-700 bg-slate-950 px-4 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
            />
            {streaming ? (
              <button
                type="button"
                onClick={handleStop}
                className="inline-flex h-11 items-center gap-2 rounded-xl bg-rose-600 px-4 text-sm font-medium text-white hover:bg-rose-500"
              >
                <Square className="h-4 w-4 fill-current" /> Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                className="inline-flex h-11 items-center gap-2 rounded-xl bg-cyan-600 px-5 text-sm font-medium text-white hover:bg-cyan-500 disabled:opacity-40"
              >
                <Send className="h-4 w-4" /> Send
              </button>
            )}
          </div>
        </form>
      </div>

      {previewState && (
        <DocumentPreviewModal
          docId={previewState.docId}
          initialPage={previewState.page}
          highlightExcerpt={previewState.excerpt}
          onClose={() => setPreviewState(null)}
        />
      )}
    </div>
  );
}

