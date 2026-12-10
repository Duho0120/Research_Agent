"""Desktop-only knowledge popup, independent of the pipeline document."""
from html import escape, unescape
from pathlib import Path
import re


ASSETS = Path(__file__).parent / "assets" / "desktop"

# The source document stays intact; the appended listener only opens the popup.
FRAME_BRIDGE = '''<script id="desktop-knowledge-bridge">
document.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (button && (button.dataset.view === 'graph' || button.hasAttribute('data-open'))) {
    event.preventDefault(); event.stopImmediatePropagation();
    parent.postMessage({type:'desktop:knowledge:open', node:button.dataset.open || null}, '*');
  }
}, true);
</script>'''


def attach_knowledge_graph(document: str) -> str:
    """Bridge knowledge controls and apply the desktop document reading layout."""
    frame = re.search(r'\bdata-srcdoc="([^"]*)"', document)
    if frame:
        inner = unescape(frame.group(1))
        reading_layout = (ASSETS / "pipeline_page_layout.html").read_text(encoding="utf-8")
        inner = inner.replace("</body>", FRAME_BRIDGE + reading_layout + "</body>", 1)
        document = document[:frame.start(1)] + escape(inner, quote=True) + document[frame.end(1):]

    fragment = (ASSETS / "knowledge_mesh.html").read_text(encoding="utf-8")
    vendor = (ASSETS / "vendor" / "d3.v7.9.0.min.js").read_text(encoding="utf-8")
    vendor = vendor.replace("</script", r"<\/script")
    fragment = fragment.replace("__KNOWLEDGE_D3_SCRIPT__", "<script>" + vendor + "</script>")
    popup = '''
<style>
#desktop-knowledge { padding:0; width:min(1280px,calc(100vw - 32px)); height:min(920px,calc(100dvh - 32px)); min-width:min(340px,calc(100vw - 24px)); min-height:300px; max-width:calc(100vw - 24px); max-height:calc(100dvh - 24px); resize:both; overflow:auto; border:1px solid #536986; border-radius:10px; background:light-dark(#FAFAF7,#1F1E1C); color:light-dark(#2C2C2A,#F1EFE8); }
#desktop-knowledge::backdrop { background:#080e1cb0; }
#desktop-knowledge .desktop-knowledge-head { position:sticky; top:0; z-index:5; display:flex; justify-content:space-between; gap:12px; align-items:center; padding:9px 16px; background:#19273e; color:#e4edff; font:13px/1.5 'Segoe UI','Malgun Gothic',sans-serif; }
#desktop-knowledge-close { font:inherit; background:#253750; color:#e4edff; border:1px solid #576d8b; border-radius:5px; padding:5px 10px; cursor:pointer; }
#desktop-knowledge #research-knowledge-mesh .km-wrap { height:min(54dvh,600px); }
</style>
<dialog id="desktop-knowledge" aria-label="연구 지식 그래프">
<header class="desktop-knowledge-head"><span>지식 그래프 · 오른쪽 아래 모서리로 크기 조절</span><button id="desktop-knowledge-close" type="button" autofocus>닫기</button></header>
''' + fragment + '''
</dialog>
<script>
(() => {
  const popup = document.getElementById('desktop-knowledge');
  const graph = document.getElementById('research-knowledge-mesh');
  const sourceFrame = document.getElementById('codex-visualization');
  let opener = null;
  const aliases = {data:'trajectory',predict:'poly',fit:'search',trial:'t015',score:'t015',compare:'ablation'};
  function open(node) {
    opener = document.activeElement;
    if (!popup.open) popup.showModal();
    if (node) graph.dispatchEvent(new CustomEvent('knowledge:select', {detail:{id:aliases[node] || node}}));
  }
  window.addEventListener('message', event => {
    if (!sourceFrame || event.source !== sourceFrame.contentWindow || event.data?.type !== 'desktop:knowledge:open') return;
    open(typeof event.data.node === 'string' ? event.data.node : null);
  });
  document.addEventListener('click', event => {
    if (!event.target.closest('#open-graph')) return;
    event.preventDefault(); event.stopImmediatePropagation(); open(null);
  }, true);
  document.getElementById('desktop-knowledge-close').addEventListener('click', () => popup.close());
  popup.addEventListener('close', () => {
    // The source frame never leaves the pipeline view; do not re-render or
    // explicitly refocus its cross-origin content when the modal closes.
    if (opener?.isConnected && opener.tagName !== 'IFRAME') opener.focus();
  });
})();
</script>
'''
    return document.replace("</body>", popup + "</body>", 1)
