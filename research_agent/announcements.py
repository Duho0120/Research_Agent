from __future__ import annotations

import html
import json
import re
import sqlite3
import threading
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_BODY_BYTES = 500_000
IMAGE_URL = re.compile(r'^/announcements/images/([0-9a-f]{32}\.(?:jpg|png))$')


class NoticeError(ValueError):
    pass


class _ArticleHTML(HTMLParser):
    tags = {'p', 'br', 'strong', 'b', 'em', 'i', 'u', 's', 'h2', 'h3', 'ul', 'ol', 'li', 'blockquote', 'a', 'figure', 'figcaption', 'img', 'div'}
    suppressed = {'script', 'style', 'iframe', 'object', 'svg', 'math', 'button'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.stack = []
        self.hidden = []
        self.images = set()

    def handle_starttag(self, tag, attrs):
        if self.hidden:
            if tag in self.suppressed:
                self.hidden.append(tag)
            return
        if tag in self.suppressed:
            self.hidden.append(tag)
            return
        if tag not in self.tags:
            return
        attrs = dict(attrs)
        safe = {}
        if tag == 'img':
            source = attrs.get('src') or ''
            match = IMAGE_URL.fullmatch(source)
            if not match:
                raise NoticeError('본문 사진은 사진 첨부 기능으로 등록해주세요.')
            self.images.add(match[1])
            safe = {'src': source, 'alt': (attrs.get('alt') or '')[:200], 'loading': 'lazy'}
        if tag == 'figure':
            safe['class'] = 'notice-image'
        if tag == 'a':
            href = attrs.get('href') or ''
            parsed = urlparse(href)
            if parsed.scheme in {'http', 'https'} and parsed.netloc:
                safe.update(href=href, target='_blank', rel='noopener noreferrer')
        style = []
        for rule in (attrs.get('style') or '').split(';'):
            name, _, value = rule.partition(':')
            name, value = name.strip().lower(), value.strip().lower()
            if name == 'text-align' and value in {'left', 'center', 'right'}:
                style.append(f'text-align:{value}')
            if tag == 'figure' and name == 'width' and re.fullmatch(r'(?:25|50|75|100)%', value):
                style.append(f'width:{value}')
            if tag == 'figure' and name in {'margin-left', 'margin-right'} and value in {'auto', '0', '0px'}:
                style.append(f'{name}:{value}')
        if style:
            safe['style'] = ';'.join(style)
        attributes = ''.join(f' {name}="{html.escape(value, quote=True)}"' for name, value in safe.items())
        self.parts.append(f'<{tag}{attributes}>')
        if tag not in {'img', 'br'}:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.pop()
            return
        if tag in self.stack:
            while self.stack:
                current = self.stack.pop()
                self.parts.append(f'</{current}>')
                if current == tag:
                    break

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(html.escape(data))

    def finish(self):
        while self.stack:
            self.parts.append(f'</{self.stack.pop()}>')
        return ''.join(self.parts), self.images


def sanitize_article(body: str):
    if not isinstance(body, str) or len(body.encode('utf-8')) > MAX_BODY_BYTES:
        raise NoticeError('본문은 500KB 이하로 작성해주세요.')
    parser = _ArticleHTML()
    parser.feed(body)
    parser.close()
    content, images = parser.finish()
    if len(content.encode('utf-8')) > MAX_BODY_BYTES:
        raise NoticeError('본문은 500KB 이하로 작성해주세요.')
    return content, images


class NoticeStore:
    def __init__(self, root: Path):
        self.root = root / 'announcements'
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        with self.connection() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS notices (
                  id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL,
                  author TEXT NOT NULL, status TEXT NOT NULL, pinned INTEGER NOT NULL,
                  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, revision INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS images (name TEXT PRIMARY KEY, mime TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS notice_images (
                  notice_id TEXT NOT NULL REFERENCES notices(id) ON DELETE CASCADE,
                  image_name TEXT NOT NULL REFERENCES images(name), PRIMARY KEY(notice_id,image_name));
                CREATE TABLE IF NOT EXISTS notice_reads (
                  user_id INTEGER NOT NULL,
                  notice_id TEXT NOT NULL REFERENCES notices(id) ON DELETE CASCADE,
                  PRIMARY KEY(user_id, notice_id));
            ''')

    @contextmanager
    def connection(self):
        with self.lock, closing(sqlite3.connect(self.root/'notices.sqlite3', timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            yield db

    def list(self, *, admin=False, query=''):
        with self.connection() as db:
            rows = db.execute('SELECT id,title,author,status,pinned,created_at,updated_at,revision FROM notices ORDER BY pinned DESC,created_at DESC').fetchall()
        return [dict(row) for row in rows if (admin or row['status']=='published') and query.casefold() in row['title'].casefold()]

    def get(self, notice_id, *, admin=False):
        with self.connection() as db:
            row = db.execute('SELECT * FROM notices WHERE id=?', (notice_id,)).fetchone()
        return dict(row) if row and (admin or row['status']=='published') else None

    def unread(self, user_id: int):
        with self.connection() as db:
            return [dict(row) for row in db.execute("""
                SELECT n.id, n.title, n.created_at FROM notices n
                WHERE n.status = 'published'
                  AND NOT EXISTS (SELECT 1 FROM notice_reads r WHERE r.user_id = ? AND r.notice_id = n.id)
                ORDER BY n.created_at DESC, n.id DESC
            """, (user_id,))]

    def inbox(self, user_id: int):
        with self.connection() as db:
            rows = db.execute("""
                SELECT n.id, n.title, n.created_at, r.notice_id IS NOT NULL AS is_read
                FROM notices n LEFT JOIN notice_reads r ON r.user_id = ? AND r.notice_id = n.id
                WHERE n.status = 'published'
                ORDER BY n.created_at DESC, n.id DESC
            """, (user_id,)).fetchall()
        inbox = {"unread": [], "read": []}
        for row in rows:
            notice = dict(row)
            group = "read" if notice.pop("is_read") else "unread"
            inbox[group].append(notice)
        return inbox

    def mark_read(self, user_id: int, notice_id: str) -> None:
        with self.connection() as db:
            db.execute("""
                INSERT OR IGNORE INTO notice_reads (user_id, notice_id)
                SELECT ?, id FROM notices WHERE id = ? AND status = 'published'
            """, (user_id, notice_id))

    def save(self, data, *, author):
        title = data.get('title')
        if not isinstance(title, str) or not title.strip() or len(title.strip()) > 150:
            raise NoticeError('제목을 1~150자로 입력해주세요.')
        status = data.get('status')
        if status not in {'draft', 'published'}:
            raise NoticeError('게시 상태가 올바르지 않습니다.')
        body, images = sanitize_article(data.get('body', ''))
        if len(images) > 50:
            raise NoticeError('한 공지에는 사진을 50장까지 첨부할 수 있습니다.')
        text = re.sub(r'<[^>]+>', '', body).strip()
        if status == 'published' and not text and not images:
            raise NoticeError('본문이나 사진을 추가해주세요.')
        notice_id = data.get('id') or uuid.uuid4().hex
        if not isinstance(notice_id, str) or not re.fullmatch(r'[0-9a-f]{32}', notice_id):
            raise NoticeError('공지 번호가 올바르지 않습니다.')
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            existing = db.execute('SELECT * FROM notices WHERE id=?', (notice_id,)).fetchone()
            if data.get('id') and not existing:
                raise NoticeError('삭제되었거나 존재하지 않는 공지입니다.')
            if existing and data.get('revision') != existing['revision']:
                raise NoticeError('다른 화면에서 수정된 글입니다. 새로고침 후 다시 작성해주세요.')
            for name in images:
                if not db.execute('SELECT 1 FROM images WHERE name=?', (name,)).fetchone():
                    raise NoticeError('등록되지 않은 사진입니다.')
            revision = (existing['revision'] if existing else 0) + 1
            db.execute('INSERT INTO notices VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title,body=excluded.body,status=excluded.status,pinned=excluded.pinned,updated_at=excluded.updated_at,revision=excluded.revision',
                       (notice_id,title.strip(),body,author,status,int(data.get('pinned') is True), existing['created_at'] if existing else now,now,revision))
            db.execute('DELETE FROM notice_images WHERE notice_id=?', (notice_id,))
            db.executemany('INSERT INTO notice_images VALUES(?,?)', [(notice_id,name) for name in images])
        return self.get(notice_id, admin=True)

    def delete(self, notice_id, revision):
        if not isinstance(notice_id, str) or not re.fullmatch(r'[0-9a-f]{32}', notice_id):
            raise NoticeError('공지 번호가 올바르지 않습니다.')
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT revision FROM notices WHERE id=?', (notice_id,)).fetchone()
            if not row or row['revision'] != revision:
                raise NoticeError('이미 삭제되었거나 수정된 공지입니다. 새로고침해주세요.')
            db.execute('DELETE FROM notices WHERE id=?', (notice_id,))

    def upload(self, content: bytes):
        from PIL import Image, ImageOps, UnidentifiedImageError

        if not content or len(content)>MAX_IMAGE_BYTES:
            raise NoticeError('사진은 한 장당 8MB 이하로 첨부해주세요.')
        try:
            with Image.open(BytesIO(content)) as source:
                if source.format not in {'JPEG','PNG','WEBP'} or source.width*source.height>20_000_000:
                    raise NoticeError('JPEG, PNG, WebP 사진만 첨부할 수 있습니다. 최대 2천만 화소입니다.')
                source.load()
                image = ImageOps.exif_transpose(source)
                image.thumbnail((2400,2400))
                alpha = 'A' in image.getbands() or 'transparency' in image.info
                image = image.convert('RGBA' if alpha else 'RGB')
                image.info.clear()
                output = BytesIO()
                image.save(output,format='PNG' if alpha else 'JPEG',**({} if alpha else {'quality':88}))
                extension, mime = ('png','image/png') if alpha else ('jpg','image/jpeg')
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as error:
            if isinstance(error, NoticeError):
                raise
            raise NoticeError('사진 파일을 읽을 수 없습니다.') from error
        name = f'{uuid.uuid4().hex}.{extension}'
        path = self.root/'images'/name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(output.getvalue())
        with self.connection() as db:
            db.execute('INSERT INTO images VALUES(?,?)', (name,mime))
        return {'url':f'/announcements/images/{name}'}

    def image(self, name, *, admin=False):
        if not IMAGE_URL.fullmatch('/announcements/images/'+name):
            return None
        with self.connection() as db:
            row = db.execute('SELECT mime FROM images WHERE name=?', (name,)).fetchone()
            visible = admin or db.execute("SELECT 1 FROM notice_images JOIN notices ON notices.id=notice_images.notice_id WHERE image_name=? AND status='published'",(name,)).fetchone()
        path = self.root/'images'/name
        return (path,row['mime']) if row and visible and path.is_file() else None


@lru_cache(maxsize=8)
def notice_store(root: Path) -> NoticeStore:
    return NoticeStore(root)
