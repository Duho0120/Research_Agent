from bs4 import BeautifulSoup
from research_agent.desktop_view import decorate_personal_page


def test_local_busy_asset_order_and_refresh_controls(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    soup=BeautifulSoup('''<html><head></head><body>
      <div class="dashboard-actions"><a href="/?competition=demo">새로고침</a></div>
      <div class="dashboard-mobile-utilities"><a href="/?competition=demo">새로고침</a></div>
      <form method="post" action="/action" class="insight-form"><input name="action" value="insight"><button name="submit_marker" value="keep">저장</button></form>
      </body></html>''','html.parser')
    decorate_personal_page(soup)
    scripts=[s.get('src') for s in soup.select('script[src]')]
    assert scripts.index('/_desktop/assets/busy.js') < scripts.index('/_desktop/assets/settings.js')
    assert scripts.index('/_desktop/assets/busy.js') < scripts.index('/_desktop/assets/paper-modal.js')
    assert len(soup.select('a[data-busy-refresh]'))==2
    assert soup.select_one('.insight-form button')['value']=='keep'
    assert soup.select_one('.insight-form input')['value']=='insight'


def test_busy_asset_uses_existing_local_capability_route(tmp_path,monkeypatch):
    import http.client,threading
    from pathlib import Path
    from research_agent import desktop_app
    monkeypatch.setenv('RESEARCH_AGENT_DATA_ROOT',str(tmp_path))
    with desktop_app.create_server() as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        client=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
        try:
            client.request('GET','/_desktop/assets/busy.js')
            response=client.getresponse();response.read();assert response.status==403
            client.request('GET','/_desktop/assets/busy.js',headers={'Cookie':f'{server.cookie_name}={server.access_token}'})
            response=client.getresponse()
            expected=(Path(desktop_app.__file__).parent/'assets/desktop/busy.js').read_bytes()
            assert response.status==200 and response.read()==expected
            assert response.getheader('Content-Type')=='application/javascript'
        finally:client.close();server.shutdown()
