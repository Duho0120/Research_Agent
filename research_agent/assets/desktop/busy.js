/* User-initiated work only. Background polling never drives these indicators. */
(() => {
  if (window.ResearchBusy) return;
  const states = new Map();
  const nativeTokens = new Map();
  const style = document.createElement('style');
  style.textContent = `
    .ra-busy { cursor:progress !important; }
    button.ra-busy,a.ra-busy { pointer-events:none; }
    .ra-busy::before { content:''; display:inline-block; vertical-align:middle; width:14px; height:14px;
      border:2px solid currentColor; border-right-color:transparent; border-radius:50%;
      box-sizing:border-box; margin-right:7px; flex-shrink:0; animation:ra-busy-turn .85s linear infinite; }
    form.ra-busy::before { display:none; }
    .ra-busy-refresh-icon::before { display:none; }
    .ra-busy-refresh-icon svg { animation:ra-busy-turn .85s linear infinite; transform-origin:center; }
    .ra-busy-status { display:block; font-size:12px; line-height:1.6; color:#087f69; margin:6px 0;
      overflow-wrap:anywhere; }
    .dashboard-actions .ra-busy-status { display:inline-block; margin:0 6px; }
    @keyframes ra-busy-turn { to { transform:rotate(360deg); } }
    @media(prefers-reduced-motion:reduce) { .ra-busy::before,.ra-busy-refresh-icon svg { animation:none; } }
  `;
  document.head.append(style);
  function begin(target, label = '처리 중입니다…') {
    if (!target) return null;
    let state = states.get(target);
    if (!state) {
      const status = document.createElement('span');
      status.className = 'ra-busy-status';
      status.setAttribute('role', 'status');
      status.setAttribute('aria-live', 'polite');
      if (target.tagName === 'FORM') target.append(status);
      else target.after(status);
      state = {tokens:new Set(), status, busy:target.getAttribute('aria-busy'),
               disabled:target.getAttribute('aria-disabled')};
      states.set(target, state);
      target.classList.add('ra-busy');
      if (target.hasAttribute('data-busy-refresh') && target.querySelector('svg')) target.classList.add('ra-busy-refresh-icon');
      target.setAttribute('aria-busy', 'true');
      // Keep native submitter name/value and FormData intact. Block duplicate
      // interaction without changing successful controls during serialization.
      if (target.matches('button,a')) target.setAttribute('aria-disabled', 'true');
    }
    const token = {target, state, label, active:true};
    state.tokens.add(token);
    state.status.textContent = label;
    return token;
  }
  function end(token) {
    if (!token?.active) return;
    token.active = false;
    const {target, state} = token;
    state.tokens.delete(token);
    if (state.tokens.size) {
      state.status.textContent = [...state.tokens].at(-1).label;
      return;
    }
    target.classList.remove('ra-busy', 'ra-busy-refresh-icon');
    for (const [name, value] of [['aria-busy',state.busy],['aria-disabled',state.disabled]]) {
      if (value === null) target.removeAttribute(name); else target.setAttribute(name, value);
    }
    state.status.remove();
    states.delete(target);
  }
  function reset() {
    for (const [form, pending] of nativeTokens) {
      form.removeEventListener('formdata', pending.onFormData);
      clearTimeout(pending.timer);
      if (pending.changedDisabled) pending.button.disabled = pending.wasDisabled;
    }
    for (const state of [...states.values()]) for (const token of [...state.tokens]) end(token);
    nativeTokens.clear();
  }
  window.ResearchBusy = {begin, end};
  document.addEventListener('submit', event => {
    const form = event.target;
    if (nativeTokens.has(form)) { event.preventDefault(); return; }
    if (event.defaultPrevented || !form.matches('form[method="post" i]')) return;
    const target = event.submitter?.formTarget || form.target;
    if (target && target !== '_self') return;
    const action = form.elements.namedItem('action')?.value;
    const label = action === 'insight' ? '인사이트를 저장하고 다음 회차 요청을 정리하고 있습니다…' :
      form.matches('[data-settings-editor]') ? '설정 변경을 저장하고 있습니다…' : '요청을 처리하고 있습니다…';
    const button = event.submitter || form.querySelector('button[type="submit"],button:not([type]),input[type="submit"]');
    const token = begin(button || form, label);
    const pending = {token, button, wasDisabled:button?.disabled, changedDisabled:false};
    // Finish the native submission task before changing successful controls.
    pending.onFormData = () => {
      pending.timer = setTimeout(() => {
        if (button && token.active) { button.disabled = true; pending.changedDisabled = true; }
      }, 0);
    };
    form.addEventListener('formdata', pending.onFormData, {once:true});
    nativeTokens.set(form, pending);
  });
  document.addEventListener('click', event => {
    if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest('a[data-busy-refresh]');
    if (!link || link.target === '_blank' || link.hasAttribute('download')) return;
    if (states.has(link)) { event.preventDefault(); return; }
    begin(link, '새로고침 중입니다…');
  });
  window.addEventListener('pageshow', event => {
    // Initial pageshow may arrive after an early user click. A fresh document
    // already has empty state; only a restored BFCache document needs reset.
    if (event.persisted) reset();
  });
})();
