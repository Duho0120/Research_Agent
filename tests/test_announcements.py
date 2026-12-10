import http.client
import json
import os
import re
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode

from PIL import Image
from research_agent import web_app
from research_agent.announcements import NoticeError, NoticeStore, sanitize_article


def photo():
    result=BytesIO()
    Image.new('RGB',(64,48),(40,130,100)).save(result,format='PNG')
    return result.getvalue()


class NoticeStoreTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.store=NoticeStore(self.root)

    def test_draft_publish_edit_pin_persistence_and_delete(self):
        image=self.store.upload(photo())
        draft=self.store.save({'title':'공지','body':f'<p>소식</p><figure style="width:50%"><img src="{image["url"]}"><figcaption>사진 설명</figcaption></figure>','status':'draft'},author='운영자')
        self.assertEqual([],self.store.list())
        self.assertIsNone(self.store.get(draft['id']))
        name=image['url'].rsplit('/',1)[1]
        self.assertIsNone(self.store.image(name))
        published=self.store.save({**draft,'status':'published','pinned':True},author='운영자')
        self.assertIn('width:50%',published['body'])
        self.assertTrue(self.store.image(name))
        self.assertEqual(published['id'],NoticeStore(self.root).list()[0]['id'])
        with self.assertRaises(NoticeError):
            self.store.save({**draft,'status':'published'},author='운영자')
        self.store.delete(published['id'],published['revision'])
        self.assertIsNone(self.store.image(name))
        self.assertIsNone(self.store.get(published['id'],admin=True))

    def test_html_is_sanitized_and_external_images_rejected(self):
        clean,_=sanitize_article('<p onclick="evil()">본문<script>alert(1)</script><a href="javascript:alert(1)">링크</a></p><svg onload="evil()"></svg>')
        self.assertNotIn('onclick',clean)
        self.assertNotIn('script',clean)
        self.assertNotIn('javascript',clean)
        self.assertNotIn('alert',clean)
        with self.assertRaises(NoticeError):
            sanitize_article('<img src="https://evil.example/track">')
        with self.assertRaises(NoticeError):
            self.store.upload(b'<svg xmlns="http://www.w3.org/2000/svg"></svg>')

    def test_title_empty_publish_unknown_image_and_path_traversal_rejected(self):
        for data in [{'title':'','body':'hello','status':'published'},
                     {'title':'공지','body':'<p><br></p>','status':'published'},
                     {'title':'공지','body':'<img src="/announcements/images/'+('a'*32)+'.jpg">','status':'published'}]:
            with self.assertRaises(NoticeError):
                self.store.save(data,author='운영자')
        self.assertIsNone(self.store.image('../../credentials.json',admin=True))

    def test_photo_metadata_is_removed_and_transparency_is_preserved(self):
        source=Image.new('RGBA',(32,24),(10,20,30,120))
        exif=Image.Exif()
        exif[270]='private photo information'
        payload=BytesIO()
        source.save(payload,format='PNG',exif=exif)
        result=self.store.upload(payload.getvalue())
        path,mime=self.store.image(result['url'].rsplit('/',1)[1],admin=True)
        self.assertEqual('image/png',mime)
        with Image.open(path) as saved:
            self.assertEqual(0,len(saved.getexif()))
            self.assertIn('A',saved.getbands())


class NoticeHTTPTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        env=patch.dict(os.environ,{'RESEARCH_AGENT_AUTH_ENABLED':'1','RESEARCH_AGENT_AUTH_DB':str(self.root/'auth.sqlite3'),
                                  'RESEARCH_AGENT_ADMIN_NAME':'운영자','RESEARCH_AGENT_ADMIN_PASSWORD':'admin-password'})
        env.start();self.addCleanup(env.stop)
        root_patch=patch.object(web_app,'project_root',return_value=self.root)
        root_patch.start();self.addCleanup(root_patch.stop)
        store=web_app.initialize_local_auth()
        store.create_user('사용자','user-password')
        class QuietHandler(web_app.ResearchAgentHandler):
            def log_message(self,*args):
                pass
        self.server=ThreadingHTTPServer(('127.0.0.1',0),QuietHandler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join,5)
        self.addCleanup(self.server.shutdown)
        self.admin=self.login('운영자','admin-password')
        self.reader=self.login('사용자','user-password')

    def request(self,method,path,*,cookie='',data=None,raw=None,header=True,form=None):
        conn=http.client.HTTPConnection(*self.server.server_address,timeout=10)
        headers={'Cookie':cookie}
        if form is not None:
            body=urlencode(form);headers['Content-Type']='application/x-www-form-urlencoded'
        elif data is not None:
            body=json.dumps(data).encode();headers['Content-Type']='application/json'
        elif raw is not None:
            body=raw;headers['Content-Type']='application/octet-stream'
        else:
            body=None
        if header:
            headers['X-Notice-Request']='1'
        conn.request(method,path,body=body,headers=headers)
        response=conn.getresponse()
        result=response.status,response.read()
        conn.close()
        return result

    def login(self,name,password):
        conn=http.client.HTTPConnection(*self.server.server_address,timeout=10)
        conn.request('POST','/login',body=urlencode({'name':name,'password':password}),headers={'Content-Type':'application/x-www-form-urlencoded'})
        response=conn.getresponse()
        response.read()
        self.assertEqual(303,response.status)
        cookie=response.getheader('Set-Cookie').split(';')[0]
        conn.close()
        return cookie

    def test_operator_only_mutations_and_editor(self):
        payload={'title':'공지','body':'<p>소식</p>','status':'published','role':'admin'}
        for endpoint,data,raw in [('/api/announcements/save',payload,None),('/api/announcements/delete',{'id':'a'*32,'revision':1},None),('/api/announcements/images',None,photo())]:
            self.assertEqual(403,self.request('POST',endpoint,cookie=self.reader,data=data,raw=raw)[0])
        self.assertEqual(403,self.request('GET','/announcements/new',cookie=self.reader)[0])
        self.assertEqual(401,self.request('POST','/api/announcements/save',data=payload)[0])
        self.assertEqual(403,self.request('POST','/api/announcements/save',cookie=self.admin,data=payload,header=False)[0])
        self.assertEqual(200,self.request('GET','/announcements/new',cookie=self.admin)[0])

    def test_catalog_notice_inbox_tracks_published_reads_per_account(self):
        store = NoticeStore(self.root)
        photo_url = store.upload(photo())["url"]
        first = store.save({
            "title": "첫 사용 안내", "status": "published",
            "body": f'<h2>실험 시작</h2><figure><img src="{photo_url}"></figure><p>마지막 문단</p>',
        }, author="운영자")
        second = store.save({"title": "실행 안내", "status": "published", "body": "<p>실행</p>"}, author="운영자")
        draft = store.save({"title": "작성 중", "status": "draft", "body": "<p>초안</p>"}, author="운영자")
        endpoint = "/api/announcements/unread"

        def unread(cookie):
            status, body = self.request("GET", endpoint, cookie=cookie)
            self.assertEqual(200, status)
            return [item["id"] for item in json.loads(body)["notices"]]

        def inbox(cookie):
            status, body = self.request("GET", f"{endpoint}?inbox=1", cookie=cookie)
            self.assertEqual(200, status)
            return {group: [item["id"] for item in notices] for group, notices in json.loads(body).items()}

        self.assertEqual(401, self.request("GET", endpoint)[0])
        self.assertCountEqual([first["id"], second["id"]], unread(self.reader))
        initial = inbox(self.reader)
        self.assertCountEqual([first["id"], second["id"]], initial["unread"])
        self.assertEqual([], initial["read"])
        self.assertEqual(404, self.request("GET", f"{endpoint}?id={draft['id']}", cookie=self.admin)[0])
        status, page = self.request("GET", "/experiments", cookie=self.reader)
        self.assertEqual(200, status)
        self.assertIn(b'<dialog id="notice-inbox"', page)
        self.assertIn(b'id="notice-bell"', page)
        self.assertLess(page.index(b'id="notice-inbox-unread"'), page.index(b'id="notice-inbox-read"'))
        csrf = re.search(rb'data-csrf="([a-f0-9]+)"', page)[1].decode()
        status, body = self.request("GET", f"{endpoint}?id={first['id']}", cookie=self.reader)
        self.assertEqual(200, status)
        self.assertIn(photo_url, json.loads(body)["body"])
        self.assertIn("마지막 문단", json.loads(body)["body"])
        self.assertEqual(2, len(unread(self.reader)))

        form = {"id": first["id"], "csrf": csrf}
        self.assertEqual(403, self.request("POST", "/api/announcements/read", cookie=self.admin, form=form)[0])
        for _ in range(2):
            status, body = self.request("POST", "/api/announcements/read", cookie=self.reader, form=form)
            self.assertEqual(200, status)
            self.assertEqual({"count": 1}, json.loads(body))
        self.assertEqual([second["id"]], unread(self.login("사용자", "user-password")))
        self.assertCountEqual([first["id"], second["id"]], unread(self.admin))
        self.assertEqual({"unread": [second["id"]], "read": [first["id"]]}, inbox(self.reader))
        self.assertEqual(initial, inbox(self.admin))
        status, body = self.request("GET", f"{endpoint}?id={first['id']}", cookie=self.reader)
        self.assertEqual(200, status)
        self.assertIn("마지막 문단", json.loads(body)["body"])
        self.assertEqual(200, self.request("GET", f"/announcements/{second['id']}", cookie=self.reader)[0])
        self.assertEqual([], unread(self.reader))
        finished = inbox(self.reader)
        self.assertEqual([], finished["unread"])
        self.assertCountEqual([first["id"], second["id"]], finished["read"])

    def test_inline_image_post_is_readable_only_after_publish(self):
        status,body=self.request('POST','/api/announcements/images',cookie=self.admin,raw=photo())
        self.assertEqual(200,status)
        url=json.loads(body)['url']
        status,body=self.request('POST','/api/announcements/save',cookie=self.admin,data={'title':'사진 공지','body':f'<p>앞</p><figure><img src="{url}"><figcaption>설명</figcaption></figure><p>뒤</p>','status':'draft'})
        self.assertEqual(200,status)
        post=json.loads(body)['post']
        path='/announcements/'+post['id']
        self.assertEqual(404,self.request('GET',path,cookie=self.reader)[0])
        self.assertEqual(404,self.request('GET',url,cookie=self.reader)[0])
        status,body=self.request('POST','/api/announcements/save',cookie=self.admin,data={**post,'status':'published'})
        self.assertEqual(200,status)
        status,body=self.request('GET',path,cookie=self.reader)
        self.assertEqual(200,status)
        self.assertIn(url,body.decode())
        self.assertNotIn('id="delete-notice"',body.decode())
        self.assertEqual(200,self.request('GET',url,cookie=self.reader)[0])
        status,body=self.request('GET','/announcements',cookie=self.reader)
        self.assertIn('사진 공지',body.decode())
        self.assertNotIn('/announcements/new',body.decode())
