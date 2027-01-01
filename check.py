"""Check the saved weights and, if available, the split and reference samples."""
import math

import numpy as np
from PIL import Image
import torch
from safetensors import safe_open
from kitten import ROOT, WEIGHTS, SCALE, generate, load_model

torch.set_num_threads(4)
with safe_open(str(WEIGHTS), framework='pt') as f:
    assert f.metadata()['step'] == '10000'
cpu = load_model('cpu')
assert sum(p.numel() for p in cpu.parameters()) == 1123779
a = generate(cpu, device='cpu', seed=27, count=2, steps=12)
b = generate(cpu, device='cpu', seed=27, count=2, steps=12)
assert np.array_equal(a,b) and a.shape == (2,32,32,3) and a.dtype == np.uint8
assert not np.array_equal(a[0],a[1])
print('CPU reload, shapes, distinct images and repeated seed OK')
if torch.cuda.is_available():
    cuda = load_model('cuda')
    out = generate(cuda, seed=42, count=16, steps=40, device='cuda')
    assert len({im.tobytes() for im in out}) == 16
    print('GPU reload and 16 distinct images OK')
    if (ROOT/'preview').is_dir():
        saved = np.stack([np.array(Image.open(p)) for p in sorted((ROOT/'preview').glob('cat-*.png'))])
        print('Mean absolute pixel difference from packaged preview', np.abs(saved.astype(float)-out).mean())
    if (ROOT/'data'/'valid.npy').is_file():
        x = torch.as_tensor(np.load(ROOT/'data'/'valid.npy'),device='cuda').float()
        x = (x - 127.5) / SCALE
        gen = torch.Generator(device='cuda').manual_seed(5819)
        t = torch.rand(len(x),device='cuda',generator=gen)
        e = torch.randn(x.shape,device='cuda',generator=gen)
        angle = t[:,None,None,None]*(math.pi/2)
        a,b = angle.cos(),angle.sin()
        mixed = (a*x+b*e).permute(0,3,1,2)
        v = (a*e-b*x).permute(0,3,1,2)
        with torch.no_grad():
            pred = torch.cat([cuda(z,u) for z,u in zip(mixed.split(64),t.split(64))])
            mse = (pred-v).square().mean().item()
        assert math.isfinite(mse) and mse < .21
        print('Held-out velocity MSE',mse)
        train = np.load(ROOT/'data'/'train.npy')
        train_set = {img.tobytes() for img in train}
        assert all(im.tobytes() not in train_set and im[:,::-1].tobytes() not in train_set for im in out)
        print('No exact or mirrored matches in training split for seed 42')
