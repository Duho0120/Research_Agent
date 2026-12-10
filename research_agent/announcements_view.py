from __future__ import annotations

import html
import json
from datetime import datetime, timedelta, timezone


def _date(value):
    return datetime.fromisoformat(value).astimezone(timezone(timedelta(hours=9))).strftime('%Y.%m.%d')


def notice_preview(post):
    return {"title": post["title"], "date": _date(post["created_at"]), "body": post["body"]}


def notice_bell(csrf: str) -> str:
    return f"""
      <button type="button" id="notice-bell" class="notice-bell" aria-label="공지 알림"
              aria-haspopup="dialog" aria-controls="notice-inbox" data-csrf="{html.escape(csrf)}">
        <span aria-hidden="true">🔔</span><span id="notice-bell-count" aria-hidden="true" hidden></span>
      </button>
    """


def notice_inbox() -> str:
    return (
        f"<style>{NOTICE_CSS}{NOTICE_INBOX_CSS}</style>"
        + """
<dialog id="notice-inbox" aria-labelledby="notice-inbox-title">
  <header class="notice-inbox-header">
    <button type="button" id="notice-inbox-back" hidden>목록</button>
    <h2 id="notice-inbox-title">공지 알림</h2>
    <form method="dialog"><button type="submit" autofocus>닫기</button></form>
  </header>
  <div id="notice-inbox-scroll">
    <p id="notice-inbox-message" role="status"></p>
    <div id="notice-inbox-list" hidden>
      <section aria-labelledby="notice-inbox-unread-heading">
        <h3 id="notice-inbox-unread-heading">읽지 않은 공지</h3>
        <ul id="notice-inbox-unread"></ul>
      </section>
      <section aria-labelledby="notice-inbox-read-heading">
        <h3 id="notice-inbox-read-heading">이미 읽은 공지</h3>
        <ul id="notice-inbox-read"></ul>
      </section>
    </div>
    <article id="notice-inbox-article" hidden>
      <h3 id="notice-inbox-article-title" tabindex="-1"></h3>
      <p id="notice-inbox-date" class="notice-meta"></p>
      <div id="notice-inbox-body" class="notice-article"></div>
    </article>
  </div>
</dialog>
"""
        + f"<script>{NOTICE_INBOX_JS}</script>"
    )


NOTICE_INBOX_CSS = """
.catalog-v2-header .notice-bell, .catalog-shell .notice-bell {
  position:relative; display:inline-grid; place-items:center; flex:0 0 auto;
  width:44px; min-height:44px; padding:0; border:1px solid var(--line); border-radius:9px;
  background:var(--panel); color:var(--ink); font-size:19px;
}
.catalog-v2-header.notice-catalog-header { display:grid; grid-template-columns:minmax(0,1fr) auto auto; }
#notice-bell-count {
  position:absolute; top:-5px; right:-5px; display:grid; place-items:center;
  min-width:20px; height:20px; padding-inline:4px; border-radius:12px;
  border:2px solid var(--panel); background:#b22b33; color:#fff; font-size:11px; font-weight:700;
}
#notice-inbox {
  width:min(720px,calc(100% - 24px)); max-height:calc(100dvh - 32px); padding:0;
  border:1px solid var(--line); border-radius:12px; background:var(--panel); color:var(--ink);
}
#notice-inbox[open] { display:flex; flex-direction:column; }
#notice-inbox::backdrop { background:rgba(10,22,27,.56); }
.notice-inbox-header {
  display:flex; align-items:center; gap:10px; padding:12px 16px; border-bottom:1px solid var(--line);
}
.notice-inbox-header h2 { margin:0; flex:1; }
.notice-inbox-header button { min-height:44px; border:1px solid var(--line); background:var(--panel); color:var(--ink); }
#notice-inbox-scroll { overflow:auto; min-height:0; padding:16px; }
#notice-inbox-message { color:var(--muted); }
#notice-inbox-message:empty { display:none; }
#notice-inbox-list section + section { margin-top:18px; padding-top:14px; border-top:1px solid var(--line); }
#notice-inbox-list h3 { margin:0 0 8px; font-size:16px; }
#notice-inbox-list ul { list-style:none; margin:0; padding:0; }
#notice-inbox-list li + li { margin-top:8px; }
#notice-inbox-list .notice-inbox-empty { color:var(--muted); font-size:14px; }
#notice-inbox-list button {
  width:100%; min-height:44px; border:1px solid var(--line); text-align:start;
  background:var(--soft); color:var(--ink); overflow-wrap:anywhere;
}
#notice-inbox-article-title { font-size:22px; overflow-wrap:anywhere; }
#notice-inbox-body figure img { max-width:100%; }
@media(max-width:620px) {
  .catalog-v2-header.notice-catalog-header { grid-template-columns:minmax(0,1fr) auto; align-items:center; }
  .notice-catalog-header .catalog-v2-actions { grid-column:1 / -1; grid-row:2; }
  .notice-catalog-header .notice-bell { grid-column:2; grid-row:1; }
  #notice-inbox-scroll { padding:12px; }
  #notice-inbox-body figure.notice-image { width:100% !important; }
}
"""

NOTICE_INBOX_JS = """
(() => {
  const get = id => document.getElementById(id);
  const bell = get("notice-bell");
  const dialog = get("notice-inbox");
  const badge = get("notice-bell-count");
  const list = get("notice-inbox-list");
  const article = get("notice-inbox-article");
  const title = get("notice-inbox-article-title");
  const message = get("notice-inbox-message");
  const back = get("notice-inbox-back");
  let generation = 0;
  let pendingRead = Promise.resolve();

  function setCount(count) {
    badge.textContent = count > 99 ? "99+" : String(count);
    badge.hidden = !count;
    bell.setAttribute("aria-label", count ? `공지 알림 · 읽지 않은 공지 ${count}건` : "공지 알림");
  }

  function renderNotices(id, notices, emptyMessage) {
    const group = get(id);
    group.replaceChildren();
    for (const notice of notices) {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = notice.title;
      button.addEventListener("click", () => openNotice(notice.id));
      item.append(button);
      group.append(item);
    }
    if (!notices.length) {
      const item = document.createElement("li");
      item.className = "notice-inbox-empty";
      item.textContent = emptyMessage;
      group.append(item);
    }
  }

  async function loadList(open) {
    const request = ++generation;
    if (open) {
      article.hidden = true;
      back.hidden = true;
      list.hidden = true;
      message.textContent = "공지 알림을 불러오는 중이에요.";
    }
    try {
      await pendingRead.catch(() => {});
      if (request !== generation) return;
      const response = await fetch("/api/announcements/unread" + (open ? "?inbox=1" : ""));
      if (!response.ok) throw new Error();
      const data = await response.json();
      if (request !== generation) return;
      setCount((open ? data.unread : data.notices).length);
      if (!open || !dialog.open) return;
      renderNotices("notice-inbox-unread", data.unread, "읽지 않은 공지가 없어요.");
      renderNotices("notice-inbox-read", data.read, "아직 읽은 공지가 없어요.");
      list.hidden = false;
      message.textContent = "";
      get("notice-inbox-scroll").scrollTop = 0;
      list.querySelector("button")?.focus();
    } catch {
      if (open && request === generation) message.textContent = "공지를 불러오지 못했어요. 다시 열어주세요.";
    }
  }

  async function openNotice(id) {
    const request = ++generation;
    message.textContent = "공지 내용을 불러오는 중이에요.";
    try {
      const response = await fetch("/api/announcements/unread?" + new URLSearchParams({id}));
      if (!response.ok) throw new Error();
      const notice = await response.json();
      if (!dialog.open || request !== generation) return;
      title.textContent = notice.title;
      get("notice-inbox-date").textContent = notice.date;
      get("notice-inbox-body").innerHTML = notice.body;
      list.hidden = true;
      article.hidden = false;
      back.hidden = false;
      message.textContent = "";
      get("notice-inbox-scroll").scrollTop = 0;
      title.focus();
      pendingRead = fetch("/api/announcements/read", {
        method: "POST", body: new URLSearchParams({id, csrf: bell.dataset.csrf}),
      }).then(read => {
        if (!read.ok) throw new Error();
        return read.json();
      });
      const result = await pendingRead;
      if (request === generation) setCount(result.count);
    } catch {
      if (request === generation) {
        message.textContent = article.hidden
          ? "공지 내용을 불러오지 못했어요. 다시 선택해주세요."
          : "읽음 상태를 저장하지 못했어요.";
      }
    }
  }

  bell.addEventListener("click", () => {
    dialog.showModal();
    loadList(true);
  });
  back.addEventListener("click", () => loadList(true));
  dialog.addEventListener("close", () => {
    bell.focus();
    loadList(false);
  });
  window.setInterval(() => {
    if (!document.hidden && !dialog.open) loadList(false);
  }, 60000);
  loadList(false);
})();
"""


def notice_content(posts, *, admin=False, post=None, editor=False, query=''):
    escape = html.escape
    if editor:
        data = post or {'title':'','body':'<p><br></p>','status':'draft','pinned':False}
        serialized = json.dumps(data, ensure_ascii=False).replace('<','\\u003c')
        return f'''<header class="notice-heading"><a href="/announcements" title="공지 목록">&#8592;</a><h1>{'공지 수정' if post else '공지 작성'}</h1><div class="notice-actions"><button type="button" id="save-draft">임시저장</button><button type="button" id="publish-notice">게시</button></div></header>
          <section class="notice-composer"><input id="notice-title" aria-label="공지 제목" placeholder="제목" maxlength="150" value="{escape(data['title'],quote=True)}">
          <div class="notice-toolbar" role="toolbar" aria-label="본문 서식">
            <button type="button" data-command="undo" title="실행 취소" aria-label="실행 취소">&#8630;</button><button type="button" data-command="redo" title="다시 실행" aria-label="다시 실행">&#8631;</button>
            <select id="text-style" aria-label="글 스타일"><option value="p">본문</option><option value="h2">제목 1</option><option value="h3">제목 2</option><option value="blockquote">인용</option></select>
            <button type="button" data-command="bold" title="굵게" aria-label="굵게"><b>B</b></button><button type="button" data-command="italic" title="기울임" aria-label="기울임"><i>I</i></button><button type="button" data-command="underline" title="밑줄" aria-label="밑줄"><u>U</u></button>
            <button type="button" data-command="insertUnorderedList" title="글머리 목록" aria-label="글머리 목록">&#8226; 목록</button><button type="button" id="insert-photo">사진</button><input type="file" id="notice-photos" accept="image/jpeg,image/png,image/webp" multiple hidden>
          </div>
          <div id="notice-editor" class="notice-article notice-editor" contenteditable="true" role="textbox" aria-label="공지 본문" aria-multiline="true"></div>
          <div id="image-controls" class="notice-image-controls" hidden><select id="image-align" aria-label="사진 정렬"><option value="left">왼쪽</option><option value="center">가운데</option><option value="right">오른쪽</option></select><select id="image-width" aria-label="사진 크기"><option value="100">100%</option><option value="75">75%</option><option value="50">50%</option><option value="25">25%</option></select><button type="button" id="image-up" title="사진 위로 이동" aria-label="사진 위로 이동">&#8593;</button><button type="button" id="image-down" title="사진 아래로 이동" aria-label="사진 아래로 이동">&#8595;</button><button type="button" id="image-delete" title="사진 삭제" aria-label="사진 삭제">&#215;</button></div>
          <footer class="notice-editor-footer"><label><input type="checkbox" id="notice-pinned" {'checked' if data['pinned'] else ''}> 상단 고정</label><span id="notice-save-state" role="status"></span></footer><p id="notice-error" class="notice-error" role="alert" hidden></p></section>
          <script type="application/json" id="notice-data">{serialized}</script>'''
    if post:
        management = f'<a href="/announcements/{post["id"]}/edit">수정</a><button type="button" id="delete-notice" data-id="{post["id"]}" data-revision="{post["revision"]}">삭제</button>' if admin else ''
        return f'''<header class="notice-heading"><a href="/announcements" title="공지 목록">&#8592;</a><span>공지사항</span><div class="notice-actions">{management}</div></header><article class="notice-reader"><header><div class="notice-tags">{'<span>상단 고정</span>' if post['pinned'] else ''}{'<span>임시저장</span>' if post['status']=='draft' else ''}</div><h1>{escape(post['title'])}</h1><p class="notice-meta">{escape(post['author'])} · {_date(post['created_at'])}</p></header><div class="notice-article">{post['body']}</div></article>'''
    rows = ''.join(f'''<a class="notice-row" href="/announcements/{p['id']}"><div class="notice-row-title">{'<span class="notice-badge">고정</span>' if p['pinned'] else ''}{'<span class="notice-draft">임시저장</span>' if p['status']=='draft' else ''}<strong>{escape(p['title'])}</strong></div><span class="notice-meta">{escape(p['author'])} · {_date(p['created_at'])}</span><span aria-hidden="true">&#8250;</span></a>''' for p in posts)
    return f'''<header class="notice-heading"><h1>공지사항</h1><div class="notice-actions">{'<a class="notice-write" href="/announcements/new">글 작성</a>' if admin else ''}</div></header><form class="notice-search" method="get"><input name="q" aria-label="공지 검색" placeholder="공지 검색" value="{escape(query,quote=True)}"><button type="submit">검색</button></form><section class="notice-list" aria-label="공지 목록">{rows or '<p class="notice-empty">검색 결과가 없습니다.</p>' if query else rows or '<p class="notice-empty">등록된 공지가 없습니다.</p>'}</section>'''


NOTICE_CSS = '''
.notice-heading{display:flex;align-items:center;gap:16px;margin-bottom:26px;min-height:44px}.notice-heading h1{font-size:26px;margin:0}.notice-heading>a{font-size:24px;background:none;color:var(--ink)}.notice-actions{margin-left:auto;display:flex;gap:8px}.notice-actions a,.notice-actions button{width:auto;padding:10px 16px;border-radius:6px;font-size:14px}.notice-actions a{border:1px solid var(--line);color:var(--ink)}.notice-actions .notice-write,#publish-notice{background:var(--accent);color:white}.notice-search{display:flex;gap:8px;max-width:440px;margin-bottom:22px}.notice-search input{min-width:0}.notice-search button{width:auto}.notice-list{border-top:2px solid var(--ink)}.notice-row{display:grid;grid-template-columns:minmax(0,1fr) auto 16px;align-items:center;gap:16px;border:0;border-bottom:1px solid var(--line);border-radius:0;padding:22px 4px;color:var(--ink);background:none}.notice-row-title{display:flex;align-items:center;gap:8px;min-width:0}.notice-row strong{overflow-wrap:anywhere;font-size:16px}.notice-meta{color:var(--muted);font-size:13px}.notice-badge,.notice-tags span{font-size:12px;color:var(--accent);background:var(--soft);padding:3px 6px;white-space:nowrap}.notice-draft{font-size:12px;color:var(--muted);white-space:nowrap}.notice-empty{padding:48px 0;color:var(--muted)}.notice-composer,.notice-reader{max-width:860px;margin:auto}.notice-reader>header{border-bottom:1px solid var(--line);padding-bottom:24px;margin-bottom:32px}.notice-reader h1{font-size:28px;line-height:1.45;overflow-wrap:anywhere}.notice-tags{display:flex;gap:8px}.notice-composer #notice-title{border:0;border-radius:0;border-bottom:1px solid var(--line);font-size:26px;font-weight:700;padding:16px 0;background:transparent}.notice-toolbar{display:flex;gap:5px;align-items:center;flex-wrap:wrap;padding:12px 0;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--panel);z-index:2}.notice-toolbar button{width:auto;min-width:36px;height:36px;padding:5px 9px;background:transparent;color:var(--ink);border:1px solid var(--line);border-radius:4px}.notice-toolbar button:hover{background:var(--soft)}.notice-toolbar select{width:auto;height:36px;padding:4px 8px}.notice-article{line-height:1.9;font-size:16px;overflow-wrap:anywhere}.notice-article p{margin:0 0 18px}.notice-article h2{font-size:24px;line-height:1.5}.notice-article h3{font-size:20px;line-height:1.5}.notice-article blockquote{border-left:3px solid var(--accent);margin:20px 0;padding:8px 20px;color:var(--muted)}.notice-editor{min-height:440px;padding:26px 0;outline:none}.notice-article figure{max-width:100%;margin:24px auto;display:block}.notice-article img{display:block;width:100%;height:auto;border-radius:4px}.notice-article figcaption{font-size:13px;color:var(--muted);text-align:center;min-height:24px;margin-top:8px}.notice-editor figure.selected{outline:2px solid var(--accent);outline-offset:5px}.notice-editor figcaption:empty:before{content:'사진 설명';color:var(--muted)}.notice-image-controls{display:flex;align-items:center;gap:8px;padding:10px;background:var(--panel);border:1px solid var(--line);border-radius:6px;position:fixed;bottom:20px;left:calc(50% + 44px);transform:translateX(-50%);z-index:4;width:max-content;max-width:calc(100% - 32px);box-shadow:0 6px 24px #0002}.notice-image-controls[hidden]{display:none}.notice-image-controls select,.notice-image-controls button{width:auto}.notice-editor-footer{display:flex;align-items:center;justify-content:space-between;gap:16px;border-top:1px solid var(--line);padding-top:18px;font-size:14px}.notice-editor-footer label{display:flex;align-items:center;gap:8px}.notice-editor-footer input{width:auto}.notice-error{color:var(--danger);padding:12px 0}.notice-save-state{color:var(--muted)}
@media(max-width:600px){.notice-heading{gap:10px;margin-bottom:20px}.notice-heading h1{font-size:22px}.notice-actions a,.notice-actions button{padding:9px 10px;font-size:13px}.notice-row{grid-template-columns:minmax(0,1fr) 16px;gap:8px;padding:18px 0}.notice-row .notice-meta{grid-column:1;grid-row:2}.notice-row>span:last-child{grid-column:2;grid-row:1}.notice-row-title{flex-wrap:wrap}.notice-toolbar{position:static}.notice-composer #notice-title{font-size:24px}.notice-reader h1{font-size:24px}.notice-editor{min-height:360px}.notice-image-controls{left:50%;flex-wrap:wrap}}
'''

NOTICE_JS = r'''
(()=>{
const editor=document.getElementById('notice-editor'), error=document.getElementById('notice-error');
const showError=message=>{if(error){error.textContent=message;error.hidden=false;error.scrollIntoView({block:'nearest'});}else alert(message);};
const api=async(url,body,raw=false)=>{
 const response=await fetch(url,{method:'POST',headers:{'Content-Type':raw?'application/octet-stream':'application/json','X-Notice-Request':'1'},body:raw?body:JSON.stringify(body)});
 const result=await response.json();if(!response.ok||!result.ok)throw Error(result.message||'저장하지 못했습니다.');return result;
};
const deleteButton=document.getElementById('delete-notice');
deleteButton?.addEventListener('click',async()=>{if(!confirm('이 공지를 삭제할까요?'))return;try{await api('/api/announcements/delete',{id:deleteButton.dataset.id,revision:Number(deleteButton.dataset.revision)});location.href='/announcements';}catch(e){showError(e.message);}});
if(!editor)return;
let post=JSON.parse(document.getElementById('notice-data').textContent), savedRange=null, selected=null, dirty=false, pending=0;
editor.innerHTML=post.body;
const controls=document.getElementById('image-controls'), state=document.getElementById('notice-save-state');
const remember=()=>{const selection=window.getSelection();if(selection.rangeCount&&editor.contains(selection.anchorNode))savedRange=selection.getRangeAt(0).cloneRange();};
const restore=()=>{editor.focus();if(savedRange&&editor.contains(savedRange.startContainer)){const selection=window.getSelection();selection.removeAllRanges();selection.addRange(savedRange);}};
const modified=()=>{dirty=true;state.textContent='저장되지 않은 변경사항';};
document.addEventListener('selectionchange',remember);editor.addEventListener('input',modified);document.getElementById('notice-title').addEventListener('input',modified);document.getElementById('notice-pinned').addEventListener('change',modified);
document.querySelectorAll('[data-command]').forEach(button=>{button.addEventListener('mousedown',e=>e.preventDefault());button.addEventListener('click',()=>{restore();document.execCommand(button.dataset.command,false);remember();modified();});});
document.getElementById('text-style').addEventListener('change',e=>{restore();document.execCommand('formatBlock',false,e.target.value);remember();modified();});
const selectImage=figure=>{editor.querySelectorAll('figure.selected').forEach(f=>f.classList.remove('selected'));selected=figure;controls.hidden=!figure;if(figure){figure.classList.add('selected');document.getElementById('image-width').value=parseInt(figure.style.width||'100');document.getElementById('image-align').value=figure.style.marginLeft==='0px'?'left':figure.style.marginRight==='0px'?'right':'center';}};
editor.addEventListener('click',e=>selectImage(e.target.closest('figure')));
const insertPhotos=async files=>{
 pending++;state.textContent='사진 첨부 중';document.getElementById('publish-notice').disabled=true;document.getElementById('save-draft').disabled=true;error.hidden=true;
 try{for(const file of files){if(file.size>8*1024*1024)throw Error('사진은 한 장당 8MB 이하로 첨부해주세요.');const insertion=savedRange?.cloneRange();const result=await api('/api/announcements/images',await file.arrayBuffer(),true);if(insertion)savedRange=insertion;restore();const figure=document.createElement('figure');figure.className='notice-image';figure.style.width='100%';const img=document.createElement('img');img.src=result.url;img.alt='';img.contentEditable='false';const caption=document.createElement('figcaption');figure.append(img,caption);
  const range=window.getSelection().rangeCount?window.getSelection().getRangeAt(0):null;let block=range?.startContainer.nodeType===3?range.startContainer.parentElement:range?.startContainer;while(block&&block.parentElement!==editor&&block!==editor)block=block.parentElement;
  let tail=null;if(block&&['P','DIV','H2','H3'].includes(block.tagName)&&block.parentElement===editor){const tailRange=range.cloneRange();tailRange.collapse(false);tailRange.setEnd(block,block.childNodes.length);tail=tailRange.extractContents();}
  if(block&&block!==editor&&block.parentElement===editor)block.after(figure);else editor.append(figure);
  const paragraph=document.createElement('p');if(tail)paragraph.append(tail);if(!paragraph.childNodes.length)paragraph.append(document.createElement('br'));figure.after(paragraph);const next=document.createRange();next.selectNodeContents(paragraph);next.collapse(true);savedRange=next;restore();modified();selectImage(figure);
 }}catch(e){showError(e.message);}finally{pending--;document.getElementById('publish-notice').disabled=!!pending;document.getElementById('save-draft').disabled=!!pending;if(!pending)state.textContent=dirty?'저장되지 않은 변경사항':'';}
};
const picker=document.getElementById('notice-photos');document.getElementById('insert-photo').addEventListener('mousedown',e=>e.preventDefault());document.getElementById('insert-photo').addEventListener('click',()=>{remember();picker.click();});picker.addEventListener('change',()=>{insertPhotos([...picker.files]);picker.value='';});
editor.addEventListener('paste',e=>{e.preventDefault();const files=[...e.clipboardData.files].filter(f=>f.type.startsWith('image/'));if(files.length){remember();insertPhotos(files);}else document.execCommand('insertText',false,e.clipboardData.getData('text/plain'));});
editor.addEventListener('dragover',e=>{if(e.dataTransfer.types.includes('Files'))e.preventDefault();});editor.addEventListener('drop',e=>{if(!e.dataTransfer.files.length)return;e.preventDefault();const range=document.caretRangeFromPoint?.(e.clientX,e.clientY);if(range&&editor.contains(range.startContainer))savedRange=range;insertPhotos([...e.dataTransfer.files]);});
document.getElementById('image-width').addEventListener('change',e=>{if(selected){selected.style.width=e.target.value+'%';modified();}});
document.getElementById('image-align').addEventListener('change',e=>{if(!selected)return;selected.style.marginLeft=e.target.value==='left'?'0':'auto';selected.style.marginRight=e.target.value==='right'?'0':'auto';modified();});
document.getElementById('image-up').addEventListener('click',()=>{if(selected?.previousElementSibling){selected.previousElementSibling.before(selected);modified();}});document.getElementById('image-down').addEventListener('click',()=>{if(selected?.nextElementSibling){selected.nextElementSibling.after(selected);modified();}});document.getElementById('image-delete').addEventListener('click',()=>{if(selected){selected.remove();selectImage(null);modified();}});
const save=async status=>{
 if(pending)return;if(status==='draft'&&post.status==='published'&&!confirm('임시저장하면 이 공지가 비공개로 전환됩니다. 계속할까요?'))return;error.hidden=true;const buttons=[document.getElementById('save-draft'),document.getElementById('publish-notice')];buttons.forEach(b=>b.disabled=true);
 try{const clone=editor.cloneNode(true);clone.querySelectorAll('figure').forEach(f=>f.classList.remove('selected'));const result=await api('/api/announcements/save',{id:post.id,revision:post.revision,title:document.getElementById('notice-title').value,body:clone.innerHTML,status,pinned:document.getElementById('notice-pinned').checked});post=result.post;dirty=false;state.textContent='임시저장 완료';if(status==='published')location.href='/announcements/'+post.id;else history.replaceState(null,'','/announcements/'+post.id+'/edit');}catch(e){showError(e.message);}finally{buttons.forEach(b=>b.disabled=false);}
};
document.getElementById('save-draft').addEventListener('click',()=>save('draft'));document.getElementById('publish-notice').addEventListener('click',()=>save('published'));window.addEventListener('beforeunload',e=>{if(dirty||pending){e.preventDefault();e.returnValue='';}});
})();
'''
