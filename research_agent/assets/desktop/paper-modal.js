/* Researcher requests and existing review actions stay in the local dashboard dialog. */
(() => {
  const dialog = document.querySelector('[data-paper-dialog]');
  const open = document.getElementById('paper-review-button');
  if (!dialog || !open) return;
  const competition = dialog.dataset.competition;
  const compose = dialog.querySelector('[data-paper-compose]');
  const results = dialog.querySelector('[data-paper-results]');
  const message = dialog.querySelector('[data-paper-message]');
  let loaded = false, selected = '', report = '', lastDetail = '', busy = false, pendingAction = false, saveTimer;
  let queue = Promise.resolve();
  let workerBusyToken = null;
  const FOLLOWUP_SUFFIX = '앞선 검색 결과를 바탕으로 제외 후보와 추가 근거를 더 조사해 주세요.';
  const note = text => { message.textContent = text; };
  const close = () => { clearTimeout(saveTimer);enqueue(save).catch(error=>note(error.message));dialog.hidden=true;open.focus(); };
  dialog.querySelector('[data-close-modal]').addEventListener('click',close);
  dialog.addEventListener('click',event=>{if(event.target===dialog)close();});
  dialog.addEventListener('keydown',event=>{
    if(event.key==='Escape'){event.preventDefault();close();}
    if(event.key==='Tab'){
      const nodes=[...dialog.querySelectorAll('button:not(:disabled),a[href],input:not([type=hidden]),textarea,select,[tabindex="0"]')].filter(node=>node.getClientRects().length);
      const first=nodes[0],last=nodes[nodes.length-1];
      if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus();}
      else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus();}
    }
  });
  const enqueue = work => { const next = queue.catch(() => {}).then(work); queue = next; return next; };
  async function json(url, options={}) {
    const token = options.method && options.method !== 'GET' && !url.includes('paper-draft')
      ? window.ResearchBusy?.begin(message, '논문 요청을 처리하고 있습니다…') : null;
    try {
    const response = await fetch(url, options);
    const raw = await response.text();
    let value;
    try { value = JSON.parse(raw); } catch (_) {
      const page = new DOMParser().parseFromString(raw, 'text/html');
      throw Error(page.querySelector('p')?.textContent || '처리 상태를 확인해 주세요.');
    }
    if (!response.ok || value.ok === false) throw Error(value.message || '요청을 처리하지 못했습니다.');
    return value;
    } finally { window.ResearchBusy?.end(token); }
  }
  function tab(name) {
    compose.hidden = name !== 'compose'; results.hidden = name !== 'history';
    dialog.querySelectorAll('[data-paper-tab]').forEach(button => button.setAttribute('aria-selected',String(button.dataset.paperTab===name)));
  }
  function applyDraft(draft) {
    const form = compose.querySelector('form');
    if (!form) return;
    form.elements.draft_revision.value = draft.revision;
    if(form.elements.attachments)form.elements.attachments.value = JSON.stringify(draft.fields.attachments || []);
    const list = form.querySelector('[data-paper-uploads]');
    if(!list)return;
    list.replaceChildren();
    for (const item of draft.uploads) {
      if (!draft.fields.attachments.includes(item.id)) continue;
      const row=document.createElement('li'); row.append(document.createTextNode(item.name+' '));
      const remove=document.createElement('button');remove.type='button';remove.dataset.paperRemove=item.id;
      remove.textContent='첨부 제외';row.append(remove);list.append(row);
    }
  }
  async function save() {
    const form = compose.querySelector('form');
    if (!form) return;
    const status = form.querySelector('[data-paper-draft-status]');
    status.textContent='초안을 저장하고 있습니다…';
    const value = await json('/_desktop/paper-draft',{method:'POST',body:new URLSearchParams(new FormData(form))});
    applyDraft(value.draft);status.textContent='초안 저장됨 · 닫았다 다시 열어도 이어서 작성할 수 있습니다.';
  }
  async function refresh(initial=false) {
    const query = new URLSearchParams({competition,proposal:selected,request:report,composer:initial?'1':'0'});
    const data = await json('/_desktop/paper-panel?'+query);
    if (initial) { compose.innerHTML=data.composer; applyDraft(data.draft); }
    const history=dialog.querySelector('[data-paper-history]');
    const groups=new Map([...history.querySelectorAll('[data-paper-topic]')].map(n=>[n.dataset.paperTopic,n.open]));
    history.innerHTML=data.history;
    history.querySelectorAll('[data-paper-topic]').forEach(n=>{if(groups.has(n.dataset.paperTopic))n.open=groups.get(n.dataset.paperTopic);});
    history.querySelectorAll('[data-paper-proposal]').forEach(n=>n.setAttribute('aria-current',String(n.dataset.paperProposal===selected)));
    if (lastDetail !== data.detail) {
      const target=dialog.querySelector('[data-paper-detail]'); const scroll=target.scrollTop;
      const expanded=[...target.querySelectorAll('details[open]>summary')].map(n=>n.textContent);
      target.innerHTML=data.detail;target.scrollTop=scroll;lastDetail=data.detail;
      target.querySelectorAll('details').forEach(n=>{if(expanded.includes(n.querySelector('summary')?.textContent))n.open=true;});
    }
    let costNote=dialog.querySelector('[data-paper-cost-state]');
    if(!costNote){costNote=document.createElement('p');costNote.dataset.paperCostState='';message.after(costNote);}
    const maximum=data.activity?.estimated_maximum_krw;
    costNote.textContent=maximum!=null?'다음 호출의 보수적 비용 예약 상한: '+Number(maximum).toFixed(2)+'원 · 실제 청구액이 아닙니다.':'';
    costNote.hidden=maximum==null;
    busy = !!data.busy;
    dialog.querySelectorAll('[data-paper-resume]').forEach(button => { button.disabled=busy; });
    if (busy && !workerBusyToken?.active) workerBusyToken = window.ResearchBusy?.begin(message, '논문 작업을 진행하고 있습니다…');
    if (!busy && workerBusyToken) { window.ResearchBusy?.end(workerBusyToken); workerBusyToken = null; }
    dialog.querySelectorAll('[data-paper-detail] form button').forEach(button => { button.disabled=busy; });
    if (busy) note('논문 작업을 처리하고 있습니다. 창을 닫아도 저장된 기록에서 상태를 확인할 수 있습니다.');
    else if(data.activity?.status && data.activity.status !== 'none') {
      const state=data.activity;
      const labels={needs_input:'설정 확인 필요',needs_budget:'예산 확인 필요',paused:'일시 중단',awaiting_external_approval:'외부 조사 승인 대기',awaiting_review:'검색 결과 검토 대기',completed:'검색 완료',completed_reused:'기존 결과 재사용',needs_recovery:'중단 상태 확인 필요',failed:'검색 중단',needs_recheck:'실험 조건 재확인'};
      note((state.code==='input_limit'?'입력 구성 수정 필요':labels[state.status]||'기록 확인')+(state.reason?' · '+state.reason:''));
    } else if(!pendingAction) note('');
  }
  open.addEventListener('click', async () => {
    dialog.hidden=false;
    const token = window.ResearchBusy?.begin(open, '논문 검색 화면을 불러오고 있습니다…');
    try { if (loaded) await enqueue(save); await refresh(true); loaded=true; tab(selected||report?'history':'compose'); }
    catch(error) { note(error.message); }
    finally { window.ResearchBusy?.end(token); }
  });
  dialog.addEventListener('input', event => {
    if (!event.target.closest('[data-paper-composer]')) return;
    clearTimeout(saveTimer);
    saveTimer=setTimeout(()=>enqueue(save).catch(error=>note(error.message)),600);
  });
  dialog.addEventListener('change', event => {
    if (event.target.matches('[data-paper-file]')) {
      const files=Array.from(event.target.files);event.target.value='';upload(files);
    } else if (event.target.closest('[data-paper-composer]')) {
      clearTimeout(saveTimer);enqueue(save).catch(error=>note(error.message));
    }
  });
  function upload(files) {
    if (!files.length) return;
    clearTimeout(saveTimer);
    enqueue(async () => {
      await save();note('PDF를 첨부하고 있습니다…');
      const body=new FormData();for(const file of files)body.append('file',file,file.name);
      const value=await json('/_desktop/paper-upload?'+new URLSearchParams({competition}),{method:'POST',body});
      applyDraft(value.draft);note('PDF 첨부와 초안 저장을 완료했습니다.');
    }).catch(error=>note(error.message));
  }
  dialog.addEventListener('click', event => {
    const resume = event.target.closest('[data-paper-resume]');
    if (resume) {
      if (busy || pendingAction) return;
      pendingAction=true;
      const key = resume.dataset.paperResume;
      const action = resume.dataset.paperResumeAction;
      if (!['prepare','continue','resume'].includes(action)) return;
      enqueue(async () => {
        await save(); selected=key; report=''; tab('history');
        await json('/_desktop/paper-action',{method:'POST',headers:{'X-Paper-Modal':'1'},
          body:new URLSearchParams({competition,proposal:key,action})});
        await refresh(); note('저장된 중단 지점부터 검색을 이어갑니다.');
      }).catch(error=>note(error.message)).finally(()=>{pendingAction=false;});
      return;
    }
    const rebuild=event.target.closest('[data-paper-rebuild]');
    if(rebuild){const form=compose.querySelector('form');form.elements.question.value=rebuild.dataset.paperRebuild;form.elements.followup_parent.value='';tab('compose');enqueue(save).catch(error=>note(error.message));return;}
    const followup=event.target.closest('[data-paper-followup]');
    if(followup){const form=compose.querySelector('form');form.elements.followup_parent.value=followup.dataset.paperParent||'';
      let base=followup.dataset.paperFollowup||'';
      while(base.endsWith('\n'+FOLLOWUP_SUFFIX))base=base.slice(0,-(FOLLOWUP_SUFFIX.length+1));
      form.elements.question.value=(base+'\n'+FOLLOWUP_SUFFIX).slice(0,1200);tab('compose');enqueue(save).catch(error=>note(error.message));return;}
    const graph = event.target.closest('a[href^="/_desktop/knowledge-graph"]');
    if (graph) {
      event.preventDefault();clearTimeout(saveTimer);
      enqueue(save).then(()=>{location.href=graph.href;}).catch(error=>note(error.message));return;
    }
    const button=event.target.closest('[data-paper-tab],[data-paper-proposal],[data-paper-report],[data-paper-remove],[data-paper-drop]');
    if (button?.dataset.paperTab) { tab(button.dataset.paperTab);if(button.dataset.paperTab==='history')refresh().catch(error=>note(error.message)); }
    if (button?.dataset.paperProposal) {selected=button.dataset.paperProposal;report='';tab('history');refresh().catch(error=>note(error.message));}
    if (button?.dataset.paperReport) {report=button.dataset.paperReport;selected='';tab('history');refresh().catch(error=>note(error.message));}
    if (button?.dataset.paperRemove) {
      const form=compose.querySelector('form');
      form.elements.attachments.value=JSON.stringify(JSON.parse(form.elements.attachments.value).filter(id=>id!==button.dataset.paperRemove));
      clearTimeout(saveTimer);enqueue(save).catch(error=>note(error.message));
    }
    if (button?.matches('[data-paper-drop]') && !event.target.matches('[data-paper-file]'))button.querySelector('input').click();
    const link=event.target.closest('[data-paper-detail] a[href^="/paper-review?"]');
    if (link) {
      event.preventDefault();const url=new URL(link.href);selected=url.searchParams.get('proposal')||'';report=url.searchParams.get('request')||'';
      refresh().catch(error=>note(error.message));
    }
  });
  dialog.addEventListener('keydown',event=>{
    if(event.target.matches('[data-paper-drop]')&&['Enter',' '].includes(event.key)){event.preventDefault();event.target.querySelector('input').click();}
  });
  for(const type of ['dragover','drop'])dialog.addEventListener(type,event=>{
    if(!event.target.closest('[data-paper-drop]'))return;
    event.preventDefault();if(type==='drop')upload(Array.from(event.dataTransfer.files));
  });
  dialog.addEventListener('submit',event=>{
    const form=event.target;event.preventDefault();clearTimeout(saveTimer);
    const submitter=event.submitter;
    if(pendingAction || busy)return;
    pendingAction=true;
    if(form.matches('[data-paper-composer]')) {
      enqueue(async()=>{
        await save();note('검토 요청을 등록하고 있습니다…');
        const data=await json('/_desktop/paper-create',{method:'POST',body:new URLSearchParams(new FormData(form))});
        applyDraft(data.draft);selected=data.proposal;report='';tab('history');await refresh();
        if(data.can_prepare && data.prepare_available && !data.busy){
          await json('/_desktop/paper-action',{method:'POST',headers:{'X-Paper-Modal':'1'},
            body:new URLSearchParams({competition,proposal:selected,action:'prepare'})});
          await refresh();note('요청을 등록하고 기존 지식 확인을 시작했습니다.');
        } else note(data.prepare_available?'저장된 요청과 검토 상태를 확인하세요.':'요청을 저장했습니다. 로컬 논문 서비스 설정 후 기존 지식 확인을 시작하세요.');
      }).catch(error=>note(error.message)).finally(()=>{pendingAction=false;});
    } else if (form.getAttribute('action')==='/_desktop/paper-action') {
      if(busy){pendingAction=false;return;}
      const body=new URLSearchParams(new FormData(form));if(submitter?.name)body.set(submitter.name,submitter.value);
      dialog.querySelectorAll('[data-paper-detail] form button').forEach(button=>{button.disabled=true;});
      json('/_desktop/paper-action',{method:'POST',headers:{'X-Paper-Modal':'1'},body}).then(async data=>{
        selected=data.proposal||selected;await refresh();note(data.started?'처리 요청을 접수했습니다. 상태를 자동으로 확인합니다.':'결정을 저장했습니다.');
      }).catch(error=>{note(error.message);refresh().catch(()=>{});}).finally(()=>{pendingAction=false;});
    }
  });
  setInterval(()=>{if(!dialog.hidden && loaded && !results.hidden)refresh().catch(error=>note(error.message));},2200);
})();
