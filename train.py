"""From-scratch CUDA training. Use prepare.py first."""
import argparse
import copy
import json
import math
import time
from pathlib import Path
import numpy as np
from PIL import Image
from safetensors.torch import save_file, load_file
from safetensors import safe_open
import torch
from kitten import ROOT, SCALE, Kitten, generate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--seed', type=int, default=3201)
    p.add_argument('--run', type=Path, default=ROOT/'runs'/'cats')
    p.add_argument('--init', type=Path, help='Start from EMA weights with fresh optimizer state')
    p.add_argument('--lr', type=float, default=.00055)
    p.add_argument('--stop-after', type=int, help='Stop early, keeping the full --steps schedule')
    args = p.parse_args()
    end = args.stop_after or args.steps
    if not 32 <= end <= args.steps:
        p.error('stop-after must be between 32 and steps')
    offset = 0
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error('Training requires a CUDA GPU with bfloat16 support. Sampling also runs on CPU.')
    if args.steps < 32 or args.batch < 1:
        p.error('Use at least 32 steps and a positive batch size.')
    run = args.run
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    gpu = 'cuda'
    def data(split):
        x = torch.from_numpy(np.load(ROOT/'data'/f'{split}.npy')).to(gpu)
        return (x.float() - 127.5) / SCALE
    train = data('train')
    valid = data('valid')
    model = Kitten().to(device=gpu, memory_format=torch.channels_last)
    if args.init:
        model.load_state_dict(load_file(str(args.init)))
        with safe_open(str(args.init), framework='pt') as f:
            offset = int(f.metadata()['step'])
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    lr = torch.tensor(5e-5, device=gpu)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01,
                            betas=(.9, .99), fused=True, capturable=True)
    params = list(model.parameters())
    avg = list(ema.parameters())
    info = dict(steps=args.steps, start=offset, updates=end, max_lr=args.lr, batch=args.batch, seed=args.seed, train=len(train),
                validation=len(valid), params=sum(w.numel() for w in params),
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    print(info, flush=True)
    (run/'config.json').write_text(json.dumps(info, indent=2)+'\n')
    def inputs(clean, t, noise):
        theta = t[:,None,None,None] * (math.pi / 2)
        a, b = theta.cos(), theta.sin()
        return (a*clean+b*noise).permute(0,3,1,2), t, (a*noise-b*clean).permute(0,3,1,2)
    # Identical validation corruptions throughout. No gradients and no augmentation.
    gen = torch.Generator(device=gpu).manual_seed(5819)
    vx, vt, vy = inputs(valid, torch.rand(len(valid), generator=gen, device=gpu),
                        torch.randn(valid.shape, generator=gen, device=gpu))
    @torch.no_grad()
    def evaluate():
        pred = torch.cat([ema(x,t) for x,t in zip(vx.split(64),vt.split(64))])
        return float((pred-vy).square().mean())
    initial = evaluate()
    print('Initial validation MSE',initial,flush=True)
    total = torch.zeros((),device=gpu)
    def step():
        opt.zero_grad(set_to_none=True)
        clean = train[torch.randint(len(train),(args.batch,),device=gpu)]
        clean = torch.where(torch.rand((args.batch,1,1,1),device=gpu)<.5, clean, clean.flip(2))
        x,t,v = inputs(clean,torch.rand(args.batch,device=gpu),torch.randn_like(clean))
        with torch.autocast(device_type=gpu,dtype=torch.bfloat16):
            pred = model(x,t)
        loss = (pred.float()-v).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg,params,.005)
            total.add_(loss.detach())
    start = time.monotonic()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(8):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    last = 0
    logs = (run/'metrics.jsonl').open('w')
    logs.write(json.dumps(dict(step=offset,valid_mse=initial))+'\n')
    for i in range(9,end+1):
        if i%25 == 9:
            frac = max(0.,(i / args.steps - .2)/.8)
            lr.fill_(args.lr * min(1.,i/250) * (.55+.45*math.cos(math.pi*frac)))
        graph.replay()
        if i % 250 == 0 or i==end or i==50:
            train_loss = float(total)/(i-last)
            total.zero_()
            last=i
            val = evaluate()
            row = dict(step=i+offset, train_mse=train_loss, valid_mse=val, lr=float(lr),
                       seconds=round(time.monotonic()-start,2),
                       peak_MiB=round(torch.cuda.max_memory_allocated()/2**20))
            print(row,flush=True)
            logs.write(json.dumps(row)+'\n')
            logs.flush()
            if not math.isfinite(train_loss + val):
                raise ValueError('Nonfinite loss')
            if i%1000 == 0 or i==end or i==250:
                temp = run/'staging.safetensors'
                save_file({k:v.detach().cpu().contiguous() for k,v in ema.state_dict().items()},
                          str(temp),metadata={'step':str(i+offset),'model':'kitten32','dataset':'AFHQ cat'})
                temp.replace(run/'ema.safetensors')
                samples = generate(ema, count=16, steps=32, seed=42, device=gpu)
                grid = samples.reshape(4,4,32,32,3).transpose(0,2,1,3,4).reshape(128,128,3)
                Image.fromarray(grid).resize((512,512), Image.Resampling.NEAREST).save(run/f'step-{i+offset:05d}.png')
    logs.close()


if __name__ == '__main__':
    main()
