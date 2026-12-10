/* Follow the current/latest trial; historical diagnostics remain on disk. */
(() => {
  const competition = document.getElementById('current-competition')?.value;
  const original = document.querySelector('.personal-workspace .progress-panel');
  if (!competition || !original) return;
  let container = document.getElementById('execution-progress-container');
  if (!container) {
    container = document.createElement('div');container.id='execution-progress-container';
    original.before(container);container.append(original);
  }
  const style=document.createElement('style');
  style.textContent=`
    .personal-workspace .execution-progress-panel { padding:0 0 24px; }
    .personal-workspace .execution-progress-panel h2 { margin-bottom:12px; }
    .personal-workspace .progress-terminal-mark { font-family:Consolas,monospace; color:#60717b; margin-right:8px; }
    .personal-workspace .research-progress-log { background:#252c34; color:#bac8d5; border:0; border-radius:6px; padding:16px 18px; max-height:180px; overflow:auto; line-height:1.8; white-space:pre-wrap; }
    .personal-workspace .research-progress-log .execution-progress-training { color:#b1e2d3; background:none; border:0; padding:0; margin:0; font:inherit; }
    .personal-workspace .research-progress-log .progress-task { display:block; }
    .personal-workspace .research-progress-log .progress-group { display:block; color:#b1e2d3; font-weight:600; }
    .personal-workspace [data-progress-dots] { display:inline-block; width:3ch; }
  `;
  document.head.append(style);
  let busy=false,queued=false,timer;
  let dots=0;
  setInterval(()=>{
    dots=(dots%3)+1;
    container.querySelectorAll('[data-task-status="started"] [data-progress-dots],[data-task-status="running"] [data-progress-dots]')
      .forEach(node=>{node.textContent='.'.repeat(dots);});
  },500);
  async function refresh() {
    clearTimeout(timer);
    if (busy) { queued=true;return; }
    if (document.hidden) { timer=setTimeout(refresh,2000);return; }
    busy=true;let active=false;
    try {
      const query=new URLSearchParams({competition});
      const response=await fetch('/_desktop/execution-progress?'+query,{cache:'no-store'});
      const data=await response.json();
      if (!response.ok || !data.ok) return;
      active=data.active;
      if (container.dataset.progressValue!==data.html) {
        const x=window.scrollX,y=window.scrollY;
        const mainLog=container.querySelector('.research-progress-log');const mainLogTop=mainLog?.scrollTop||0;
        const followEnd=!mainLog || mainLog.scrollHeight-mainLog.clientHeight-mainLogTop<12;
        container.innerHTML=data.html;container.dataset.progressValue=data.html;
        const nextLog=container.querySelector('.research-progress-log');if(nextLog)nextLog.scrollTop=followEnd?nextLog.scrollHeight:mainLogTop;
        window.scrollTo(x,y);
      }
    } catch (_) {
      // Preserve the last received record during a temporary connection failure.
    } finally {
      busy=false;
      if (queued) { queued=false;timer=setTimeout(refresh,0); }
      else timer=setTimeout(refresh,active?1500:4000);
    }
  }
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh();});
  document.addEventListener('submit',event=>{if(event.target.id==='start-experiment-form')setTimeout(refresh,300);});
  refresh();
})();
