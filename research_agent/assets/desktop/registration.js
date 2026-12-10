/* Shared registration interactions for the local catalog and dashboard. */
(() => {
  document.querySelectorAll('form[action="/_desktop/personal-prepare"]').forEach(form => {
    form.addEventListener('submit', () => {
      const status = document.createElement('div');
      status.className = 'personal-preview-status';
      status.setAttribute('role', 'status');
      const core = document.createElement('span');
      core.className = 'personal-run-core';
      for(let index=0; index<3; index++) core.appendChild(document.createElement('span'));
      status.append(core, document.createTextNode('데이터와 실행 환경을 확인하고 있습니다…'));
      form.appendChild(status);
      form.querySelector('button').disabled = true;
    });
  });
  const modal = document.getElementById('new-experiment-modal');
  if (!modal) return;

  const selector = modal.querySelector('#personal-registration-type');
  const personal = modal.querySelector('form.personal-registration');
  const initialCompetition = modal.querySelector('[data-registration-competition]').cloneNode(true);
  const completion = document.createElement('section');
  completion.hidden = true;
  completion.dataset.registrationCompletion = '';
  modal.querySelector('.modal').appendChild(completion);

  function statusFor(form) {
    let status = form.querySelector('[data-modal-registration-status]');
    if (!status) {
      status = document.createElement('div');
      status.dataset.modalRegistrationStatus = '';
      status.className = 'personal-preview-status';
      status.setAttribute('role', 'status');
      form.appendChild(status);
    }
    return status;
  }

  function showProgress(status, text) {
    const core = document.createElement('span');
    core.className = 'personal-run-core';
    core.setAttribute('aria-hidden', 'true');
    for (let index = 0; index < 3; index++) core.appendChild(document.createElement('span'));
    status.replaceChildren(core, document.createTextNode(text));
  }

  function showCompletion(result) {
    const draft = result.status === 'draft';
    const title = document.createElement('h3');
    title.textContent = draft ? '초안을 저장했습니다.' : '실험을 등록했습니다.';
    const text = document.createElement('p');
    text.textContent = result.title || result.message || result.competition;
      if (result.preparation_error) text.textContent += ' · 데이터·실행 환경 확인 필요: ' + result.preparation_error;
    const link = document.createElement('a');
    link.textContent = draft ? '초안 이어서 작성' : '실험 보기';
    link.href = draft
      ? '/experiments?' + new URLSearchParams({resume: result.competition})
      : '/?' + new URLSearchParams({competition: result.competition});
    const close = document.createElement('button');
    close.type = 'button';
    close.textContent = '닫기';
    close.addEventListener('click', () => {
      modal.hidden = true;
      document.body.style.overflow = '';
    });
    completion.replaceChildren(title, text, link, close);
    completion.hidden = false;
    personal.hidden = true;
    modal.querySelector('[data-registration-competition]').hidden = true;
    modal.querySelector('[data-registration-review]')?.remove();
    selector.hidden = true;
    modal.querySelector('label[for="personal-registration-type"]').hidden = true;
    modal.dataset.registrationComplete = 'true';

    const grid = document.querySelector('.personal-catalog-grid');
    if (grid) {
      const filter = document.querySelector('.personal-catalog-filters [aria-current=page]');
      const isPersonal = selector.value === 'local_research';
      const activeFilter = filter ? new URL(filter.href).searchParams.get('kind') : 'all';
      const visible = activeFilter !== 'personal' && activeFilter !== 'competitions'
        || activeFilter === 'personal' && isPersonal || activeFilter === 'competitions' && !isPersonal;
      let card = [...grid.querySelectorAll('a')].find(item => {
        const query = new URL(item.href).searchParams;
        return (query.get('competition') || query.get('resume')) === result.competition;
      });
      if (visible) {
        if (!card) {
          card = document.createElement('a');
          card.className = 'personal-catalog-card';
          grid.querySelector('p')?.remove();
          grid.appendChild(card);
        }
        card.href = link.href;
        const name = document.createElement('strong');
        name.textContent = result.title || result.competition;
        const detail = document.createElement('small');
        detail.textContent = (isPersonal ? '개인 실험' : selector.options[selector.selectedIndex].text)
          + (draft ? ' · 작성 중' : ' · 등록 완료');
        card.replaceChildren(name, detail);
      }
    }
    completion.scrollIntoView({block: 'nearest'});
  }

  window.showRegistrationReview = (form, html) => {
    const parsed = new DOMParser().parseFromString(html, 'text/html');
    const shell = parsed.querySelector('.personal-plan-shell');
    if (!shell) throw Error('등록 내용을 불러오지 못했습니다.');
    modal.querySelector('[data-registration-review]')?.remove();
    const review = document.createElement('div');
    review.dataset.registrationReview = '';
    for (const child of shell.children) {
      if (child.matches('section') && !child.querySelector('form.personal-registration')
          || child.matches('form.button-row') || child.matches('[role="alert"]')) {
        review.appendChild(document.importNode(child, true));
      }
    }
    form.before(review);
    review.scrollIntoView({block: 'start'});
  };

  function bindCompetitionFiles(form, files = []) {
    const input = form.querySelector('#upload-file-input');
    const zone = form.querySelector('#upload-drop-zone');
    const list = form.querySelector('#upload-file-list');
    form.registrationFiles = files;
    if (!input || !zone || !list) return;
    function render() {
      list.replaceChildren();
      form.registrationFiles.forEach((file, index) => {
        const item = document.createElement('li');
        const name = document.createElement('span');
        name.textContent = file.name;
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.textContent = '×';
        remove.addEventListener('click', () => { form.registrationFiles.splice(index, 1); render(); });
        item.append(name, remove);
        list.appendChild(item);
      });
    }
    function add(files) { form.registrationFiles.push(...Array.from(files)); render(); }
    zone.addEventListener('click', event => { if (event.target !== input) input.click(); });
    zone.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); input.click(); }
    });
    input.addEventListener('change', () => { add(input.files); input.value = ''; });
    ['dragover', 'dragenter'].forEach(name => zone.addEventListener(name, event => {
      event.preventDefault(); zone.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach(name => zone.addEventListener(name, event => {
      event.preventDefault(); zone.classList.remove('dragover');
    }));
    zone.addEventListener('drop', event => add(event.dataTransfer.files));
    render();
  }

  document.addEventListener('submit', async event => {
    const form = event.target;
    if (!modal.contains(form)) return;
    const personalConfirmation = form.matches('form[action="/_desktop/personal-experiment"]:not(.personal-registration)');
    const competition = form.hasAttribute('data-registration-competition');
    if (!personalConfirmation && !competition) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    const submitter = event.submitter;
    const body = new URLSearchParams(new FormData(form));
    const action = submitter?.value || (personalConfirmation ? 'confirm' : 'new_experiment_analyze');
    body.set('action', action);
    const status = statusFor(form);
    showProgress(status, action === 'new_experiment_analyze' ? '등록 내용을 확인하고 있습니다…' : '실험을 등록하고 있습니다…');
    if (submitter) submitter.disabled = true;
    form.inert = true;
    try {
      if (personalConfirmation) {
        const response = await fetch('/_desktop/personal-experiment', {
          method: 'POST', body, headers: {'X-Registration-Modal': '1'},
        });
        const text = await response.text();
        let result;
        try { result = JSON.parse(text); }
        catch (_) { window.showRegistrationReview(personal, text); return; }
        if (!response.ok || !result.ok) throw Error(result.message || '등록하지 못했습니다.');
        showCompletion(result);
      } else if (action === 'new_experiment_analyze') {
        const response = await fetch('/_desktop/registration-analyze', {method: 'POST', body});
        const result = await response.json();
        if (!response.ok || !result.ok) throw Error(result.message || '등록 내용을 확인하지 못했습니다.');
        const parsed = new DOMParser().parseFromString(result.html, 'text/html');
        const replacement = document.importNode(parsed.querySelector('form'), true);
        replacement.dataset.registrationCompetition = '';
        replacement.dataset.successPath = location.pathname;
        replacement.querySelector('[name="platform"]')?.closest('.field')?.remove();
        const platform = document.createElement('input');
        platform.type = 'hidden'; platform.name = 'platform'; platform.value = selector.value;
        replacement.appendChild(platform);
        form.replaceWith(replacement);
        bindCompetitionFiles(replacement, form.registrationFiles || []);
        replacement.scrollIntoView({block: 'start'});
      } else if (action === 'new_experiment') {
        if (!form.registrationResult) {
          const response = await fetch('/api/register-experiment', {method: 'POST', body});
          const result = await response.json();
          if (!response.ok || !result.ok) throw Error(result.message || '등록하지 못했습니다.');
          form.registrationResult = result;
        }
        const result = form.registrationResult;
        if (form.registrationFiles?.length) {
          showProgress(status, '첨부 데이터를 저장하고 있습니다…');
          const upload = new FormData();
          form.registrationFiles.forEach(file => upload.append('file', file, file.name));
          const response = await fetch('/api/upload-data?' + new URLSearchParams({competition: result.competition}), {
            method: 'POST', body: upload,
          });
          const uploaded = await response.json();
          if (!response.ok || !uploaded.ok) throw Error(uploaded.message || '데이터 첨부를 다시 시도하세요.');
          form.registrationFiles = [];
        }
        showCompletion({...result, title: body.get('topic') || result.competition});
      }
    } catch (error) {
      status.textContent = error.message;
    } finally {
      if (submitter) submitter.disabled = false;
      form.inert = false;
    }
  }, true);

  selector.addEventListener('change', () => modal.querySelector('[data-registration-review]')?.remove());
  document.querySelectorAll('[data-open-modal="new-experiment-modal"]').forEach(button => {
    button.addEventListener('click', () => {
      if (modal.dataset.registrationComplete !== 'true') return;
      modal.dataset.registrationComplete = 'false';
      completion.hidden = true;
      personal.reset();
      personal.querySelectorAll('textarea,select,input:not([type="hidden"])').forEach(field => { field.value = ''; });
      personal.elements.namedItem('experiment_id').value = 'personal-' + crypto.randomUUID().replaceAll('-', '');
      personal.elements.namedItem('input_revision').value = '0';
      personal.querySelector('.personal-preview-status').textContent = '';
      personal.querySelector('.personal-autosave-status').textContent = '입력하면 자동 저장됩니다.';
      personal.dispatchEvent(new Event('personal-registration-reset'));
      const replacement = initialCompetition.cloneNode(true);
      modal.querySelector('[data-registration-competition]').replaceWith(replacement);
      bindCompetitionFiles(replacement);
      selector.hidden = false;
      modal.querySelector('label[for="personal-registration-type"]').hidden = false;
      selector.value = '';
      selector.dispatchEvent(new Event('change'));
    });
  });
})();
