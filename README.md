# Kitten32

Kitten32 generates tiny cat portraits directly from Gaussian noise. It has 1,123,779 trainable parameters. The supplied checkpoint is a local, noncommercial experiment trained from scratch. No text prompts, reference images, online inference or pretrained models are used when sampling.

![Unselected 16-image grid, seed 42](preview/grid.png)

## Double-click to run

[Download the offline ZIP](https://github.com/xxsteven69xx/kitten32/raw/refs/heads/main/Kitten32-offline.zip), extract it and open **Kitten32.html** in a modern desktop browser. No install, account, server, Python or internet connection is required. The file contains the denoiser weights, ONNX Runtime Web, fonts and preview images.

1. Choose 1, 4, 9 or 16 kittens. Start with 40 steps and an empty seed.
2. Click **Generate kittens**. Choose a kitten to view it and save a native 32×32 PNG or a nearest-neighbor enlargement.
3. Use **Grid** for a contact sheet or **Save all** for a ZIP containing each PNG and the settings. Open **History** to revisit a litter.

The browser runs the model on CPU using WebAssembly SIMD. A seed repeats the initial noise. **History** keeps up to 20 recent runs in browser storage when available. Save your favorites before moving the HTML file or clearing site data. Images are AI-generated and have no durable watermark. This is a noncommercial experiment.

Tested by opening the HTML directly from disk in Chrome on Linux. The same file is intended for Windows and macOS browsers with WebAssembly SIMD and Web Workers. Native Windows and macOS testing is outstanding.

## Optional Python interface

The Python version can use NVIDIA CUDA. It writes complete batches to `samples/` with a seed and settings file. In the repository folder with Python 3.12 installed, run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python web_ui.py
```

Open http://127.0.0.1:7832 in your browser. On Windows, use `py -3.12` in place of `python3` and `.venv\Scripts\python.exe` in place of `.venv/bin/python`. For a Linux desktop with systemd, `./web-ui` starts a local background service. Stop it with `systemctl --user stop kitten32.service`.

For command-line generation or verification in an existing environment

```bash
.venv/bin/python sample.py --seed 42 --count 16 --steps 40
.venv/bin/python sample.py --seed 1701 --count 4 --device cpu
.venv/bin/python check.py
```

## Rebuild the portable file

The checked-in HTML and ZIP are ready to run. To rebuild with the Python environment above and Node.js installed, run

```bash
.venv/bin/python -m pip install onnx==1.19.1
npm ci --prefix portable --ignore-scripts
.venv/bin/python portable/export.py
.venv/bin/python portable/build.py
```

The wrapper embeds ONNX Runtime Web 1.22.0, fflate 0.8.2, DM Sans and Space Grotesk. Their notices are included in the HTML. The default sampler in the browser and PyTorch uses 40 deterministic steps. On a fixed input at t = 0.75 the maximum absolute denoiser difference was 1.26e-6 or less over 3,072 values. On the four-image seed 42 check the largest difference was one level per color channel.

The preview uses all 16 outputs of a single batch with seed 42 and 40 DDIM steps on CUDA. Sampling is deterministic for a fixed environment and batch. Floating point differences across devices can change individual pixels. The low resolution causes smudged fur and sometimes uneven eyes, unusual colors or incomplete faces. The Python PNG files carry ordinary descriptive metadata. It is removable and does not establish legal compliance.

## Training and evaluation

A time-conditioned convolutional U-Net predicts velocity along a cosine noise schedule. It works in RGB at 32, 16 and 8 pixels per side. Weights in `kitten32.safetensors` are exponential moving averages. The training code uses CUDA graphs, bfloat16 and AdamW. The sample code runs in float32 and needs no training data.

The data preparation script verifies a pinned 64×64 AFHQ cat dataset, converts to RGB, downsamples with Lanczos, checks for exact and mirrored duplicates, and splits 5,397 training photos from 256 validation photos. Only the training split receives random horizontal flips. The log reports mean squared velocity error for fixed noisy validation inputs. Lower is better for denoising. This score does not measure realism, novelty or image diversity.

Validation mean squared error fell from 0.84467 at initialization to 0.19192 at step 10,000. The replay test found 16 distinct outputs in the displayed grid and zero exact or horizontally mirrored matches to training photos. This check cannot rule out approximate copies. See the logs in `training/`.

The first job was interrupted after the 6,750-step log. The last saved EMA had 6,000 updates. A fresh optimizer trained it for another 4,000 steps at a lower peak learning rate. The 750 discarded updates are excluded from the final model's history. The second run started at the same held-out loss as the 6,000-step checkpoint. Training is stochastic and exact weights can vary.

To reproduce the two stages, use a CUDA GPU with bfloat16 support. This run used Python 3.12.16, PyTorch 2.8.0+cu128, NumPy 2.6.0, Pillow 13.0.0, safetensors 0.8.0 and PyArrow 27.0.0. The preparation step downloads about 46 MB on the first run.

```bash
.venv/bin/python -m pip install pyarrow
.venv/bin/python prepare.py
.venv/bin/python train.py --steps 10000 --stop-after 6000 --run runs/first
.venv/bin/python train.py --init runs/first/ema.safetensors --steps 4000 --lr .00022 --seed 3202 --run runs/second
```

The new weights are saved at `runs/second/ema.safetensors`. Training uses new output directories to preserve earlier checkpoints. Replace the top-level checkpoint only if you wish to change the sampler's default weights.

## Dataset credit and limits

The [Animal Faces-HQ dataset](https://github.com/clovaai/stargan-v2#animal-faces-hq-dataset-afhq) is credited to NAVER Corporation and Yunjey Choi, Youngjung Uh, Jaejun Yoo and Jung-Woo Ha, *StarGAN v2: Diverse Image Synthesis for Multiple Domains*, CVPR 2020. It is provided under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This project uses the [64×64 cat-only copy by luethan2025](https://huggingface.co/datasets/luethan2025/AFHQ-Cat-64x64/tree/61edd046794b0bc3cf6b130f3707d429fb3aa4c1), resized and augmented as described above. The package excludes the source photos. Keep this experiment noncommercial.
