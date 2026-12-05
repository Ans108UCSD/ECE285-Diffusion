"""Generate images with the trained EMA model and compute FID / Inception Score with
pytorch-ignite, following https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/
(images resized to 299x299 with bilinear interpolation, ignite.metrics.FID and InceptionScore).
FID uses the 2048-d pool3 features; inputs are ImageNet-normalized."""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ignite.metrics import FID, InceptionScore
from ignite.metrics.gan.utils import InceptionModel
from torchvision.utils import save_image
from diffusion import UNet, GaussianDiffusion

p = argparse.ArgumentParser()
p.add_argument("--run", default="runs/ddpm64")
p.add_argument("--n", type=int, default=5000)
p.add_argument("--sampler", default="ddim")  # ddim | ddpm
p.add_argument("--steps", type=int, default=100)
p.add_argument("--bs", type=int, default=250)
p.add_argument("--tag", default=None)
p.add_argument("--seed", type=int, default=123)
p.add_argument("--device", default="cuda")
p.add_argument("--reuse", default=None, help="tag of an existing eval whose first n samples to reuse")
args = p.parse_args()
dev = args.device
cfg = json.load(open(f"{args.run}/args.json"))
tag = args.tag or f"{args.sampler}{args.steps}_n{args.n}"
out = f"{args.run}/eval_{tag}"; os.makedirs(out, exist_ok=True)

# ---- generate
gen_path = f"{out}/samples.pt"
if args.reuse and not os.path.exists(gen_path):
    torch.save(torch.load(f"{args.run}/eval_{args.reuse}/samples.pt")[:args.n].clone(), gen_path)
if not os.path.exists(gen_path):
    model = UNet(ch=cfg["ch"], ch_mult=tuple(int(c) for c in cfg["mult"]), img_size=cfg["size"]).to(dev)
    ck = f"{args.run}/ckpt.pt" if os.path.exists(f"{args.run}/ckpt.pt") else f"{args.run}/ema.pt"  # ema.pt: EMA weights only
    model.load_state_dict(torch.load(ck, map_location=dev)["ema"]); model.eval()
    diff = GaussianDiffusion().to(dev)
    torch.manual_seed(args.seed)
    xs, t0 = [], time.time()
    for i in range(0, args.n, args.bs):
        shape = (min(args.bs, args.n - i), 3, cfg["size"], cfg["size"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            x = diff.ddim_sample(model, shape, dev, steps=args.steps) if args.sampler == "ddim" \
                else diff.ddpm_sample(model, shape, dev)
        xs.append(x.add(1).div(2).clamp(0, 1).mul(255).round().byte().cpu())
        print(f"generated {i+shape[0]}/{args.n}  {time.time()-t0:.0f}s", flush=True)
    gen = torch.cat(xs); torch.save(gen, gen_path)
    json.dump({"gen_seconds": time.time() - t0}, open(f"{out}/timing.json", "w"))
gen = torch.load(gen_path)
save_image(gen[:64].float() / 255, f"{out}/grid.png", nrow=8, padding=2)
os.makedirs(f"{out}/png", exist_ok=True)
for i in range(min(len(gen), 200)):
    Image.fromarray(gen[i].permute(1, 2, 0).numpy()).save(f"{out}/png/{i:04d}.png")

# ---- real images, at the same resolution the model was trained on
files = sorted(glob.glob(f"{cfg['data']}/*"))
real = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB").resize((cfg["size"], cfg["size"]), Image.BICUBIC))
                                  for f in files])).permute(0, 3, 1, 2)


IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to299(u8):
    """uint8 [B,3,64,64] -> bilinear 299x299, ImageNet-normalized (what torchvision's Inception-v3 expects)."""
    x = F.interpolate(u8.to(dev).float() / 255, size=(299, 299), mode="bilinear", align_corners=False)
    return (x - IMNET_MEAN.to(dev)) / IMNET_STD.to(dev)


# ignite's FID defaults to the 1000-d softmax output as features; use the 2048-d pool3 features of the
# original FID definition instead. IS keeps ignite's default (softmax class probabilities).
pool3 = InceptionModel(return_features=True, device=dev)
new_fid = lambda: FID(num_features=2048, feature_extractor=pool3, device=dev)
fid = new_fid(); is_gen = InceptionScore(device=dev); is_real = InceptionScore(device=dev)
rp = real[torch.randperm(len(real), generator=torch.Generator().manual_seed(0))]
m = min(len(gen), len(rp))
with torch.no_grad():
    for i in range(0, m, 100):
        g, r = to299(gen[i:i + 100]), to299(rp[i:i + 100])
        fid.update((g, r)); is_gen.update(g); is_real.update(r)
res = {"tag": tag, "n_gen": len(gen), "n_real": m, "FID": float(fid.compute()), "IS": float(is_gen.compute()),
       "IS_real": float(is_real.compute())}


def real_vs_real(n):
    """reference floor: FID between two disjoint random sets of n real images"""
    f = new_fid()
    with torch.no_grad():
        for i in range(0, n, 100):
            j = min(100, n - i)
            f.update((to299(rp[i:i + j]), to299(rp[n + i:n + i + j])))
    return float(f.compute())


res["FID_real_vs_real_2000"] = real_vs_real(2000)
res["FID_real_vs_real_half"] = real_vs_real(len(rp) // 2)
print(res)
json.dump(res, open(f"{out}/metrics.json", "w"), indent=1)
