"""Fetch the pinned, noncommercial AFHQ cat subset and make a repeatable split."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from PIL import Image
import pyarrow as pa

SOURCE = ("https://huggingface.co/datasets/luethan2025/AFHQ-Cat-64x64/resolve/"
          "61edd046794b0bc3cf6b130f3707d429fb3aa4c1/train/data-00000-of-00001.arrow")
DIGEST = '4eb43b7f56c032f0718c5c384b569af68abbed890d11ccc1f80c44c9bd6cb9c3'
base = Path(__file__).resolve().parent / 'data'
base.mkdir(exist_ok=True)
raw = base / 'cats.arrow'
if not raw.is_file():
    with urlopen(SOURCE, timeout=120) as stream:
        data = stream.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Downloaded file failed SHA-256 check")
    raw.write_bytes(data)
if sha256(raw.read_bytes()).hexdigest() != DIGEST:
    raise ValueError("Local cats.arrow failed SHA-256 check")

rows = pa.ipc.open_stream(str(raw)).read_all()['image']
# Keep duplicate or exactly mirrored photos from crossing the split.
seen = set()
imgs = []
for row in rows:
    with Image.open(BytesIO(row['bytes'].as_py())) as im:
        arr = np.asarray(im.convert('RGB').resize((32, 32), Image.Resampling.LANCZOS))
    key = min(arr.tobytes(), arr[:, ::-1].tobytes())
    if key not in seen:
        imgs.append(arr)
        seen.add(key)
imgs = np.stack(imgs)
rng = np.random.default_rng(20270101)
rng.shuffle(imgs)
np.save(base / 'train.npy', imgs[256:])
np.save(base / 'valid.npy', imgs[:256])
print(f'{len(rows)} input rows, {len(imgs)} unique, {len(imgs)-256} train, 256 validation')
print('training channel mean, std', imgs[256:].mean((0,1,2)), imgs[256:].std((0,1,2)))
