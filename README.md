# ECE 285 HW3 — Denoising Diffusion on Histopathology Images

A DDPM (Ho et al., 2020) implemented from scratch in PyTorch and trained on the
*Histopathology* folder (5,179 H&E images) of the Kaggle dataset
[`rushilprajapati/data-final`](https://www.kaggle.com/datasets/rushilprajapati/data-final) at 64×64.
Report: [`report/report.pdf`](report/report.pdf).

| File | Contents |
|---|---|
| `diffusion.py` | U-Net (17.2M params, ch 64, mult (1,2,2,4), attention at 16×16) and `GaussianDiffusion` (linear β, ε-prediction loss, DDPM and DDIM samplers) |
| `train.py` | Training: AdamW 2e-4, 1k warm-up, batch 64, 40k steps, EMA 0.9995, dihedral augmentation, bf16 |
| `evaluate.py` | Sampling + FID / Inception Score with PyTorch-Ignite (FID on 2048-d pool3 features) |
| `plot_loss.py` | Training-loss figure |
| `nn_check.py` | Memorization check (nearest training neighbour in pixel space) |
| `run_evals.sh` | All evaluations reported in the paper |
| `runs/ddpm64/` | Config, loss log, EMA weights (`ema.pt`), sample grids during training, metrics of every evaluation |

## Results (2,000 samples each)

| Sampler | NFE | FID ↓ | IS ↑ |
|---|---|---|---|
| DDIM | 25 | 71.3 | 4.10 |
| DDIM | 50 | 63.0 | 4.23 |
| DDIM | 100 | 62.6 | 4.15 |
| **DDPM** | **1000** | **29.4** | 3.88 |
| Real vs. real | — | 17.7 | 4.43 |

## Usage

```bash
pip install -r requirements.txt
# download the dataset so that the images are in data/data/Histopathology/
python train.py                                   # ~4 h on an RTX 4060 Laptop (8 GB)
python evaluate.py --sampler ddpm --steps 1000 --n 2000 --bs 500 --tag ddpm1000_n2000
python evaluate.py --sampler ddim --steps 100  --n 2000 --tag ddim100_n2000
python plot_loss.py runs/ddpm64
python nn_check.py ddpm1000_n2000
```

`evaluate.py` uses `runs/ddpm64/ckpt.pt` if present (full training state, not in the repo because of its size)
and otherwise the EMA weights in `runs/ddpm64/ema.pt`.
