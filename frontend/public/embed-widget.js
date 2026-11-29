(function () {
  var scriptEl = document.currentScript;
  if (!scriptEl) return;

  var origin = '';
  try {
    origin = scriptEl.getAttribute('data-host') || new URL(scriptEl.src).origin;
  } catch (e) {
    origin = window.location.origin;
  }

  var title = scriptEl.getAttribute('data-title') || 'Assistant';
  var theme = scriptEl.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
  var accent = scriptEl.getAttribute('data-accent') || '#0891b2';
  var position = scriptEl.getAttribute('data-position') === 'bottom-left' ? 'left' : 'right';
  var welcome = scriptEl.getAttribute('data-welcome') || '';
  var placeholder = scriptEl.getAttribute('data-placeholder') || '';
  var docIds = scriptEl.getAttribute('data-doc-ids') || '';

  var params = new URLSearchParams();
  params.set('title', title);
  params.set('theme', theme);
  params.set('accent', accent);
  if (welcome) params.set('welcome', welcome);
  if (placeholder) params.set('placeholder', placeholder);
  if (docIds) params.set('doc_ids', docIds);
  params.set('apiBase', origin);

  var iframeUrl = origin.replace(/\/+$/, '') + '/embed?' + params.toString();

  var container = document.createElement('div');
  container.setAttribute('data-rag-embed-widget', 'true');
  container.style.position = 'fixed';
  container.style.bottom = '20px';
  container.style[position] = '20px';
  container.style.zIndex = '2147483000';
  container.style.fontFamily = 'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';

  var panel = document.createElement('div');
  panel.style.display = 'none';
  panel.style.width = 'min(390px, calc(100vw - 24px))';
  panel.style.height = 'min(580px, calc(100vh - 100px))';
  panel.style.marginBottom = '12px';
  panel.style.borderRadius = '16px';
  panel.style.overflow = 'hidden';
  panel.style.boxShadow = '0 20px 45px rgba(0, 0, 0, 0.35)';
  panel.style.border = theme === 'light' ? '1px solid #e2e8f0' : '1px solid #1e293b';

  var iframe = document.createElement('iframe');
  iframe.src = iframeUrl;
  iframe.title = title;
  iframe.style.width = '100%';
  iframe.style.height = '100%';
  iframe.style.border = '0';
  iframe.setAttribute('loading', 'lazy');
  panel.appendChild(iframe);

  var btn = document.createElement('button');
  btn.type = 'button';
  btn.setAttribute('aria-label', 'Toggle chat');
  btn.style.width = '56px';
  btn.style.height = '56px';
  btn.style.borderRadius = '9999px';
  btn.style.border = '0';
  btn.style.cursor = 'pointer';
  btn.style.backgroundColor = accent;
  btn.style.color = '#ffffff';
  btn.style.boxShadow = '0 10px 25px rgba(0, 0, 0, 0.3)';
  btn.style.display = 'flex';
  btn.style.alignItems = 'center';
  btn.style.justifyContent = 'center';
  btn.style.marginLeft = position === 'right' ? 'auto' : '0';

  var chatIcon =
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>';
  var closeIcon =
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>';
  btn.innerHTML = chatIcon;

  var isOpen = false;
  btn.addEventListener('click', function () {
    isOpen = !isOpen;
    panel.style.display = isOpen ? 'block' : 'none';
    btn.innerHTML = isOpen ? closeIcon : chatIcon;
  });

  container.appendChild(panel);
  container.appendChild(btn);

  if (document.body) {
    document.body.appendChild(container);
  } else {
    window.addEventListener('DOMContentLoaded', function () {
      document.body.appendChild(container);
    });
  }
})();

