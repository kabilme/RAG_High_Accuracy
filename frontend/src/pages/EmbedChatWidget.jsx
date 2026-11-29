import React, { useEffect, useMemo, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Send, Square, RotateCcw, Copy, Check, MessageCircle } from 'lucide-react';

export default function EmbedChatWidget() {
  const params = useMemo(() => new URLSearchParams(window.location.search), []);
  const title = params.get('title') || 'Assistant';
  const theme = params.get('theme') === 'light' ? 'light' : 'dark';
  const accent = params.get('accent') || '#0891b2';
  const placeholder = params.get('placeholder') || 'Type your message...';
  const welcomeText = params.get('welcome') || 'Hello! How can I help you today?';
  const docIdsParam = params.get('doc_ids') || '';
  const apiBase = (params.get('apiBase') || '').replace(/\/+$/, '');
  const documentIds = useMemo(
    () =>
      docIdsParam
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean),
    [docIdsParam]
  );

  const [online, setOnline] = useState(false);
  const [statusChecked, setStatusChecked] = useState(false);
  const [conversationId, setConversationId] = useState(null);
  const [messages, setMessages] = useState([
    { id: 'welcome', role: 'assistant', content: welcomeText },
  ]);
  const [input, setInput] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [streamId, setStreamId] = useState(null);
  const [copiedId, setCopiedId] = useState(null);

  const abortRef = useRef(null);
  const bottomRef = useRef(null);

  const checkStatus = async () => {
    if (typeof navigator !== 'undefined' && navigator.onLine === false) {
      setOnline(false);
      setStatusChecked(true);
      return;
    }
    try {
      const res = await fetch(`${apiBase}/api/embed/status`);
      if (!res.ok) {
        setOnline(false);
      } else {
        const data = await res.json();
        setOnline(Boolean(data.online));
      }
    } catch {
      setOnline(false);
    } finally {
      setStatusChecked(true);
    }
  };

  useEffect(() => {
    checkStatus();
    const timer = setInterval(checkStatus, 10000);
    const onOffline = () => setOnline(false);
    const onOnline = () => checkStatus();
    window.addEventListener('offline', onOffline);
    window.addEventListener('online', onOnline);
    return () => {
      clearInterval(timer);
      window.removeEventListener('offline', onOffline);
      window.removeEventListener('online', onOnline);
    };
  }, [apiBase]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streaming]);

  const handleReset = () => {
    if (streaming) return;
    setConversationId(null);
    setMessages([{ id: 'welcome', role: 'assistant', content: welcomeText }]);
  };

  const handleStop = async () => {
    if (streamId) {
      try {
        await fetch(`${apiBase}/api/embed/stop/${streamId}`, { method: 'POST' });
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
    if (!query || streaming || !online) return;

    setInput('');
    setStreaming(true);

    const userMsgId = `u_${Date.now()}`;
    const asstMsgId = `a_${Date.now()}`;
    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: 'user', content: query },
      { id: asstMsgId, role: 'assistant', content: '' },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch(`${apiBase}/api/embed/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          conversation_id: conversationId,
          query,
          document_ids: documentIds.length ? documentIds : null,
        }),
        signal: controller.signal,
      });

      if (!res.ok) {
        throw new Error('offline');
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
            if (eventName === 'meta') {
              if (parsed.stream_id) setStreamId(parsed.stream_id);
              if (parsed.conversation_id) setConversationId(parsed.conversation_id);
              if (typeof parsed.online === 'boolean') setOnline(parsed.online);
            } else if (eventName === 'token') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === asstMsgId ? { ...m, content: m.content + (parsed.token || '') } : m
                )
              );
            } else if (eventName === 'final') {
              if (typeof parsed.online === 'boolean') setOnline(parsed.online);
              if (parsed.conversation_id) setConversationId(parsed.conversation_id);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === asstMsgId
                    ? { ...m, id: parsed.message_id || asstMsgId, content: parsed.answer || m.content }
                    : m
                )
              );
            } else if (eventName === 'error') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === asstMsgId
                    ? { ...m, content: parsed.error || 'Unable to respond right now.' }
                    : m
                )
              );
            }
          } catch {
            // ignore malformed SSE packet
          }
        }
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        setOnline(false);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === asstMsgId && !m.content
              ? { ...m, content: 'Chat is currently offline. Please try again later.' }
              : m
          )
        );
      }
    } finally {
      setStreaming(false);
      setStreamId(null);
      abortRef.current = null;
    }
  };

  const handleCopy = (msg) => {
    navigator.clipboard.writeText(msg.content);
    setCopiedId(msg.id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const isLight = theme === 'light';
  const shellCls = isLight ? 'bg-white text-slate-900' : 'bg-slate-950 text-slate-100';
  const headerCls = isLight
    ? 'border-slate-200 bg-slate-50 text-slate-900'
    : 'border-slate-800 bg-slate-900 text-white';
  const assistantBubbleCls = isLight
    ? 'border border-slate-200 bg-slate-100 text-slate-800'
    : 'border border-slate-800 bg-slate-900 text-slate-100';
  const inputAreaCls = isLight
    ? 'border-slate-200 bg-slate-50'
    : 'border-slate-800 bg-slate-900/80';
  const textareaCls = isLight
    ? 'border-slate-300 bg-white text-slate-900 placeholder-slate-400'
    : 'border-slate-700 bg-slate-950 text-slate-100 placeholder-slate-500';

  return (
    <div className={`flex h-screen w-full flex-col overflow-hidden ${shellCls}`}>
      {/* Minimal Header: Title + Online/Offline status only */}
      <header className={`flex items-center justify-between border-b px-4 py-3 ${headerCls}`}>
        <div className="flex items-center gap-2.5">
          <div
            className="flex h-8 w-8 items-center justify-center rounded-full text-white"
            style={{ backgroundColor: accent }}
          >
            <MessageCircle className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-semibold leading-tight">{title}</div>
            <div className="mt-0.5 flex items-center gap-1.5 text-xs">
              <span
                className={`inline-block h-2 w-2 rounded-full ${
                  online ? 'bg-emerald-500' : 'bg-rose-500'
                }`}
              />
              <span className={online ? 'text-emerald-500 font-medium' : 'text-rose-400 font-medium'}>
                {!statusChecked ? 'Offline' : online ? 'Online' : 'Offline'}
              </span>
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={handleReset}
          disabled={streaming}
          title="New conversation"
          className={`rounded-lg p-1.5 transition ${
            isLight
              ? 'text-slate-500 hover:bg-slate-200 hover:text-slate-900'
              : 'text-slate-400 hover:bg-slate-800 hover:text-white'
          } disabled:opacity-40`}
        >
          <RotateCcw className="h-4 w-4" />
        </button>
      </header>

      {/* Message List */}
      <div className="flex-1 overflow-y-auto px-4 py-4 space-y-3">
        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
          >
            <div
              className={`max-w-[85%] rounded-2xl px-3.5 py-2.5 text-sm ${
                msg.role === 'user' ? 'text-white' : assistantBubbleCls
              }`}
              style={msg.role === 'user' ? { backgroundColor: accent } : undefined}
            >
              {msg.role === 'user' ? (
                <p className="whitespace-pre-wrap">{msg.content}</p>
              ) : (
                <div>
                  <div className={isLight ? 'text-sm leading-relaxed' : 'rag-markdown text-sm'}>
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {msg.content || (streaming ? '...' : '')}
                    </ReactMarkdown>
                  </div>
                  {msg.content && msg.id !== 'welcome' && (
                    <div className="mt-1.5 flex justify-end">
                      <button
                        type="button"
                        onClick={() => handleCopy(msg)}
                        className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] ${
                          isLight
                            ? 'text-slate-500 hover:bg-slate-200'
                            : 'text-slate-400 hover:bg-slate-800'
                        }`}
                      >
                        {copiedId === msg.id ? (
                          <Check className="h-3 w-3 text-emerald-500" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                        {copiedId === msg.id ? 'Copied' : 'Copy'}
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      {/* Input Footer */}
      <form onSubmit={handleSend} className={`border-t p-3 ${inputAreaCls}`}>
        {!online && statusChecked && (
          <div className="mb-2 rounded-lg bg-rose-500/10 px-3 py-1.5 text-center text-xs text-rose-400">
            Chat is currently offline.
          </div>
        )}
        <div className="flex items-end gap-2">
          <textarea
            rows={1}
            value={input}
            disabled={!online && !streaming}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
            placeholder={online ? placeholder : 'Chat is offline'}
            className={`max-h-28 flex-1 resize-none rounded-xl border px-3 py-2 text-sm focus:outline-none disabled:opacity-50 ${textareaCls}`}
          />
          {streaming ? (
            <button
              type="button"
              onClick={handleStop}
              className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-rose-600 text-white hover:bg-rose-500"
              aria-label="Stop"
            >
              <Square className="h-4 w-4 fill-current" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={!online || !input.trim()}
              className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl text-white transition disabled:opacity-40"
              style={{ backgroundColor: accent }}
              aria-label="Send"
            >
              <Send className="h-4 w-4" />
            </button>
          )}
        </div>
      </form>
    </div>
  );
}

