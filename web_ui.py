"""Loopback-only Kitten32 UI. The browser never receives the model or filesystem paths."""
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path
import re
import secrets
from threading import Lock
import time
import traceback
from urllib.parse import urlsplit
from zipfile import ZipFile

from PIL import Image, PngImagePlugin
import torch
from kitten import ROOT, generate, load_model
from sample import save_batch

PORT = 7832
WEB = ROOT / 'web'
RUNS = ROOT / 'samples'
BATCH_ID = r'\d{8}T\d{6}-\d{1,10}(?:-[0-9a-f]{8})?'
ASSET = re.compile(rf'/runs/(preview|{BATCH_ID})/(grid\.png|cat-\d{{2}}(?:-large)?\.png|litter\.zip)')
FILES = {'/':'index.html','/kitten.css':'kitten.css','/kitten.js':'kitten.js',
         '/DM.woff2':'DM.woff2','/Space.woff2':'Space.woff2','/icon.svg':'icon.svg',
         '/mascot.svg':'mascot.svg'}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DEVICE_NAME = torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'
torch.set_num_threads(min(4,torch.get_num_threads()))
lock = Lock()
model = None


def read_run(path):
    if path.is_symlink() or not (path/'run.json').is_file():
        return None
    try:
        meta = json.loads((path/'run.json').read_text())
        if meta['model'] != 'Kitten32 v1' or not 1 <= meta['count'] <= 64:
            return None
        return dict(id=path.name, **{k:meta[k] for k in ('seed','count','steps','created_utc','device')})
    except (OSError, KeyError, TypeError, ValueError):
        return None


def history():
    items = [read_run(ROOT/'preview')]
    if RUNS.exists():
        items.extend(read_run(p) for p in RUNS.iterdir() if re.fullmatch(BATCH_ID,p.name))
    return sorted(filter(None,items),key=lambda r:r['created_utc'],reverse=True)


def produce(count, seed, steps):
    global model
    if model is None:
        model = load_model(DEVICE)
    start = time.monotonic()
    images = generate(model, seed=seed, count=count, steps=steps, device=DEVICE)
    now = datetime.now(timezone.utc)
    out = RUNS / f'{now:%Y%m%dT%H%M%S}-{seed}-{secrets.token_hex(4)}'
    save_batch(images, out, seed, steps, DEVICE, now)
    return dict(**read_run(out), seconds=round(time.monotonic()-start,3))


class UI(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def local(self):
        return self.headers.get('Host') in (f'127.0.0.1:{PORT}', f'localhost:{PORT}')

    def send(self, data, kind='application/json', code=200, download=None):
        self.send_response(code)
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Content-Security-Policy',
                         "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'")
        self.send_header('Cache-Control','private, max-age=86400, immutable'
                         if kind == 'image/png' else 'no-store')
        if download:
            self.send_header('Content-Disposition',f'attachment; filename="{download}"')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def reply(self, content, code=200):
        self.send(json.dumps(content).encode(), code=code)

    def do_GET(self):
        if not self.local():
            return self.reply({'error':'Local access only'},403)
        route = urlsplit(self.path).path
        if route in FILES:
            src = WEB/FILES[route]
            return self.send(src.read_bytes(),mimetypes.guess_type(src.name)[0])
        if route == '/api/history':
            return self.reply(dict(device=DEVICE_NAME, runs=history()))
        match = ASSET.fullmatch(route)
        if not match:
            return self.send_error(404)
        batch, file = match.groups()
        folder = ROOT/'preview' if batch=='preview' else RUNS/batch
        meta = read_run(folder)
        if not meta:
            return self.send_error(404)
        if file == 'litter.zip':
            buf = BytesIO()
            with ZipFile(buf, 'w') as z:
                files = ['grid.png','run.json']+[f'cat-{n+1:02}.png' for n in range(meta['count'])]
                for name in files:
                    f = folder/name
                    if f.is_file() and not f.is_symlink():
                        z.write(f,name)
            return self.send(buf.getvalue(),'application/zip',download=f"kitten32-{meta['seed']}.zip")
        src = folder/file.replace('-large.png','.png')
        if src.is_symlink() or not src.is_file():
            return self.send_error(404)
        if '-large' in file:
            with Image.open(src) as cat:
                note = PngImagePlugin.PngInfo()
                note.add_text('Description',cat.info.get('Description','AI-generated image'))
                buf = BytesIO()
                cat.resize((512,512),Image.Resampling.NEAREST).save(buf,format='PNG',pnginfo=note)
                return self.send(buf.getvalue(),'image/png')
        return self.send(src.read_bytes(),'image/png')

    def do_POST(self):
        if not self.local() or self.headers.get('Origin') != 'http://'+self.headers.get('Host',''):
            return self.reply({'error':'Local requests only'},403)
        if self.path != '/api/generate':
            return self.send_error(404)
        try:
            length = int(self.headers.get('Content-Length','0'))
            if not 0 < length <= 1024 or self.headers.get_content_type() != 'application/json':
                raise ValueError
            request = json.loads(self.rfile.read(length))
            seed, count, steps = (request[k] for k in ('seed','count','steps'))
            if seed is None:
                seed = secrets.randbits(32)
            if (any(type(x) is not int for x in (seed, steps, count)) or
                    not (0 <= seed < 2**32 and 1 <= steps <= 100 and count in (1,4,9,16))):
                raise ValueError
        except (KeyError, ValueError, TypeError):
            return self.reply({'error':'Check the batch size, seed and steps.'},400)
        if not lock.acquire(blocking=False):
            return self.reply({'error':'Another litter is generating. Try again shortly.'},409)
        try:
            self.reply(produce(count,seed,steps))
        except Exception:
            traceback.print_exc()
            self.reply({'error':'Generation failed. Check the Kitten32 service log.'},500)
        finally:
            lock.release()


if __name__ == '__main__':
    with ThreadingHTTPServer(('127.0.0.1',PORT),UI) as server:
        print(f'Kitten32 at http://127.0.0.1:{PORT} on {DEVICE_NAME}',flush=True)
        server.serve_forever()
