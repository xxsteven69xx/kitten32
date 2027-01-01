"""Generate a contact sheet and original-resolution RGB files. Fully offline."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets

from PIL import Image, PngImagePlugin
import torch

from kitten import ROOT, generate, load_model


def contact_sheet(images, cols=4, scale=5):
    rows = (len(images)+cols-1)//cols
    size = 32*scale
    gap = max(2, scale)
    grid = Image.new('RGB', ((size+gap)*cols+gap, (size+gap)*rows+gap), '#191819')
    for i, arr in enumerate(images):
        tile = Image.fromarray(arr).resize((size,size), Image.Resampling.NEAREST)
        grid.paste(tile, (gap+(i%cols)*(size+gap), gap+(i//cols)*(size+gap)))
    return grid


def save_batch(images, out, seed, steps, device, now):
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(model='Kitten32 v1', source='AI-generated image', seed=seed, count=len(images),
                steps=steps, device=device, created_utc=now.isoformat())
    def save(image, name):
        note = PngImagePlugin.PngInfo()
        note.add_text('Software', 'Kitten32 v1')
        note.add_text('Description', json.dumps({**meta,'file':name}))
        image.save(out/name,pnginfo=note)
    for index, image in enumerate(images,1):
        save(Image.fromarray(image), f'cat-{index:02}.png')
    save(contact_sheet(images, cols=min(4,len(images))), 'grid.png')
    (out/'run.json').write_text(json.dumps(meta, indent=2)+'\n')
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=None, help='0 to 4294967295. Random by default.')
    p.add_argument('--steps', type=int, default=40, help='DDIM denoising steps, default 40')
    p.add_argument('--count', type=int, default=16, help='1 to 64 cats')
    p.add_argument('--device', choices=['cuda','cpu','auto'], default='auto')
    p.add_argument('--out', type=Path, help='New output directory')
    args = p.parse_args()
    seed = secrets.randbits(32) if args.seed is None else args.seed
    if not 0 <= seed < 2**32 or not 1 <= args.count <= 64 or not 1 <= args.steps <= 1000:
        p.error('Use a 32-bit unsigned seed, 1–64 cats and 1–1000 steps.')
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        torch.set_num_threads(min(4,torch.get_num_threads()))
    now = datetime.now(timezone.utc)
    out = args.out or ROOT/'samples'/f"{now:%Y%m%dT%H%M%S}-{seed}"
    if out.exists():
        p.error(f'Output exists. Choose a new directory with --out. ({out})')
    model = load_model(device)
    images = generate(model, seed=seed, count=args.count, steps=args.steps, device=device)
    save_batch(images, out, seed, args.steps, device, now)
    print(f'{len(images)} cats | seed {seed} | {device} | {args.steps} steps')
    print(out.resolve()/'grid.png')


if __name__ == '__main__':
    main()
