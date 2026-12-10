/* Local settings editor: persistent plan status, explicit save, stable status placement. */
// Keep ordinary anchor navigation; show feedback while the server builds a page.
document.addEventListener('click', event => {
  if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  const link = event.target.closest('a.personal-catalog-card');
  if (!link || link.target === '_blank' || !new URL(link.href).searchParams.has('competition')) return;
  if (link.getAttribute('aria-busy') === 'true') { event.preventDefault(); return; }
  if (window.ResearchBusy) { window.ResearchBusy.begin(link, '실험 대시보드를 여는 중입니다…'); return; }
  document.querySelectorAll('[data-dashboard-opening]').forEach(node => node.remove());
  const status = document.createElement('small');
  status.dataset.dashboardOpening = '';
  status.setAttribute('role', 'status');
  status.textContent = '실험 대시보드를 여는 중입니다…';
  link.appendChild(status);
  link.setAttribute('aria-busy', 'true');
});
window.addEventListener('pageshow', event => {
  if (window.ResearchBusy && !event.persisted) return;
  document.querySelectorAll('[data-dashboard-opening]').forEach(node => node.remove());
  document.querySelectorAll('a.personal-catalog-card[aria-busy]').forEach(node => node.removeAttribute('aria-busy'));
});
document.addEventListener('click', async event => {
  const button = event.target.closest('[data-evaluation-suggest]');
  if (!button) return;
  const form = button.closest('form');
  const status = form.querySelector('[data-evaluation-status]');
  const busyToken = window.ResearchBusy?.begin(button, '평가 항목을 분석하고 있습니다…');
  button.disabled = true;
  try {
    const response = await fetch('/_desktop/evaluation-suggest', {method:'POST', body:new URLSearchParams(new FormData(form))});
    if (!response.ok) throw Error('평가 항목 제안을 불러오지 못했습니다.');
    const result = await response.json();
    for (const key of ['metric','direction','interest_metrics','focus_classes','class_metrics']) {
      form.elements[key].value = result[key] || '';
      form.elements[key].dispatchEvent(new Event('input', {bubbles:true}));
    }
    status.textContent = result.message;
  } catch (error) { status.textContent = error.message; }
  finally { button.disabled = false; window.ResearchBusy?.end(busyToken); }
});
(() => {
  const panel = document.querySelector('[data-plan-status]');
  if (panel) {
    let active = true;
    async function poll() {
      if (!active) return;
      try {
        const response = await fetch('/_desktop/personal-plan-status?' + new URLSearchParams({competition:panel.dataset.experiment}));
        if (!response.ok) throw Error();
        const result = await response.json();
        panel.dataset.status = result.status || '';
        const message = panel.querySelector('[data-plan-message]');
        if (result.message && message.textContent !== result.message) message.textContent = result.message;
        document.querySelectorAll('[data-plan-inline]').forEach(node => {
          if (result.message && node.textContent !== result.message) node.textContent = result.message;
        });
        document.querySelectorAll('[data-plan-dashboard]').forEach(node => {
          const busy = ['pending','running','waiting'].includes(result.status);
          node.setAttribute('aria-disabled', String(busy));
          node.tabIndex = busy ? -1 : 0;
          node.textContent = busy ? '계획 갱신 대기·진행 중…' : result.status === 'ready' ? '대시보드에서 갱신된 계획 확인' : '대시보드에서 계획 확인';
        });
        panel.querySelector('[data-plan-retry]').hidden = result.status !== 'failed';
        active = ['pending','running','waiting'].includes(result.status);
      } catch (_) { /* Keep the last confirmed message, retry without discarding edits. */ }
      if (active) setTimeout(poll, 1800);
    }
    poll();
  }
  document.querySelectorAll('form[data-settings-editor]').forEach(form => {
    const status = form.querySelector('[data-editor-status]');
    form.addEventListener('input', () => { status.textContent = '수정 중 · 저장하면 다음 회차에 반영됩니다.'; });
    form.addEventListener('submit', () => { status.textContent = '변경을 저장하고 있습니다…'; form.querySelector('button').disabled = true; });
  });
  document.querySelectorAll('[data-dataset-exclude]').forEach(form => form.addEventListener('submit', event => {
    if (!confirm('이 데이터를 다음 회차 입력에서 제외할까요? 원본 파일과 이전 회차 기록은 보존됩니다.')) event.preventDefault();
  }));
  document.querySelectorAll('form[action="/_desktop/personal-dataset"]').forEach(form => form.addEventListener('submit', event => {
    if (form.personalUploading || form.personalUploadFailed) event.preventDefault();
  }));
  const detail = document.querySelector('#start-request-notice .personal-run-copy small');
  if (detail) {
    const normalize = () => {
      const value = detail.textContent.replace(/\btrial_(\d+)\b/g, (_, n) => Number(n) + '회차');
      if (value !== detail.textContent) detail.textContent = value;
    };
    new MutationObserver(normalize).observe(detail, {childList:true,characterData:true,subtree:true});
    normalize();
  }
})();

// Local table layout, including older packaged apps that load this asset.
// Hidden submission cells must not reserve colgroup widths in Chromium.
(() => {
  if (!document.querySelector('.personal-workspace')) return;
  const style = document.createElement('style');
  style.id = 'personal-trial-table-layout-style';
  style.textContent = `
    .personal-workspace .trial-table { table-layout:auto; width:100%; min-width:0; }
    .personal-workspace .trial-table colgroup { display:none; }
    .personal-workspace .trial-table th[hidden],
    .personal-workspace .trial-table td[hidden] { display:none !important; }
    .personal-workspace .trial-table .trial-change-summary { display:table-cell !important; min-width:190px; max-width:300px; white-space:normal; }
    .personal-workspace .trial-table th.trial-change-summary { color:#087f69; }
    .personal-workspace .trial-change-axis { display:block; font-weight:650; margin-bottom:4px; }
    .personal-workspace .trial-change-detail { display:-webkit-box; -webkit-box-orient:vertical; -webkit-line-clamp:1; overflow:hidden; color:#657580; line-height:1.55; overflow-wrap:anywhere; }
    .personal-workspace .trial-change-mobile { color:#657580; line-height:1.6; }
    .personal-workspace .trial-table td.artifact-output-cell { min-width:142px; white-space:normal; }
    .personal-workspace .trial-table .artifact-links { display:flex; flex-wrap:wrap; align-items:center; gap:4px; max-width:100%; }
    .personal-workspace .trial-table .artifact-links>.artifact-chip {
      display:inline-flex; align-items:center; justify-content:center; box-sizing:border-box;
      white-space:nowrap; margin:0; min-height:28px; padding:5px 8px; font-size:11px; line-height:1.35;
    }
  `;
  document.head.append(style);
  function arrange() {
    document.querySelectorAll('.trial-table td').forEach(cell => {
      const chips = [...cell.children].filter(node => node.classList.contains('artifact-chip'));
      if (!chips.length) return;
      cell.classList.add('artifact-output-cell');
      const group = document.createElement('div');
      group.className = 'artifact-links';
      chips[0].before(group);
      chips.forEach(chip => group.append(chip));
    });
  }
  arrange();
  const panel = document.getElementById('execution-trial-list');
  if (panel) new MutationObserver(arrange).observe(panel, {childList:true,subtree:true});
})();

// Document emphasis is a view over immutable text, not a rewritten artifact.
(() => {
  if (!document.querySelector('.personal-workspace')) return;
  const body = document.getElementById('artifact-modal-body');
  if (!body) return;
  const style = document.createElement('style');
  style.textContent = `
    .personal-workspace .artifact-change-legend { font-size:12px; color:#657580; margin:0 0 10px; }
    .personal-workspace .artifact-change-text { color:#087f69; font-weight:700; }
    .personal-workspace .artifact-change-lead { font-size:12px; margin:0 0 12px; line-height:1.7; }
    .personal-workspace .artifact-change-note { font-size:12px; color:#657580; margin:0 0 10px; }
  `;
  document.head.append(style);
  const legend = document.createElement('p');
  legend.className = 'artifact-change-legend';
  const lead = document.createElement('p');
  lead.className = 'artifact-change-lead';
  const note = document.createElement('p');
  note.className = 'artifact-change-note';
  body.before(legend, note, lead);
  window.resetTrialArtifact = () => {
    for (const element of [legend, lead, note]) { element.hidden = true; element.replaceChildren(); }
  };
  window.resetTrialArtifact();
  window.renderTrialArtifact = (target, payload) => {
    const view = payload.change_view;
    if (!view || !['plan', 'structure'].includes(view.kind) || !Array.isArray(view.lines)) return false;
    if (view.lines.map(line => line.text).join('') !== payload.content) return false;
    window.resetTrialArtifact();
    const accent = document.createElement('span');
    accent.className = 'artifact-change-text';
    accent.textContent = '초록색은 이번 변경';
    legend.append(accent, document.createTextNode(', 일반 글씨는 유지된 내용입니다.'));
    legend.hidden = false;
    if (view.note) { note.textContent = view.note; note.hidden = false; }
    if (view.lead) {
      const change = document.createElement('strong');
      change.className = 'artifact-change-text';
      change.textContent = view.lead;
      lead.append(document.createTextNode('이번 변경 · '), change);
      lead.hidden = false;
    }
    const fragment = document.createDocumentFragment();
    for (const line of view.lines) {
      if (line.changed) {
        const changed = document.createElement('strong');
        changed.className = 'artifact-change-text';
        changed.textContent = line.text;
        fragment.append(changed);
      } else fragment.append(document.createTextNode(line.text));
    }
    target.replaceChildren(fragment);
    return true;
  };
})();
