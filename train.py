import argparse, copy, glob, json, os, time
import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image
from diffusion import UNet, GaussianDiffusion

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/data/Histopathology")
p.add_argument("--out", default="runs/ddpm64")
p.add_argument("--size", type=int, default=64)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--steps", type=int, default=40000)
p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--ema", type=float, default=0.9995)
p.add_argument("--sample_every", type=int, default=5000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ch", type=int, default=64)
p.add_argument("--mult", default="1224")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
json.dump(vars(args), open(f"{args.out}/args.json", "w"), indent=1)
torch.manual_seed(args.seed)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True

# Load the whole dataset onto the GPU (5179 x 3 x 64 x 64), scaled to [-1, 1].
files = sorted(glob.glob(f"{args.data}/*"))
data = np.stack([np.asarray(Image.open(f).convert("RGB").resize((args.size, args.size), Image.BICUBIC)) for f in files])
data = torch.from_numpy(data).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(dev)
print("data", data.shape)


def batch(bs):
    x = data[torch.randint(0, len(data), (bs,), device=dev)]
    # dihedral augmentation (tissue has no canonical orientation): random flip + rot90
    if torch.rand(()) < 0.5: x = x.flip(3)
    return torch.rot90(x, int(torch.randint(0, 4, ())), (2, 3))


model = UNet(ch=args.ch, ch_mult=tuple(int(c) for c in args.mult), img_size=args.size).to(dev)
ema = copy.deepcopy(model).eval().requires_grad_(False)
diff = GaussianDiffusion().to(dev)
print("params %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6))
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))

log = open(f"{args.out}/loss.csv", "a")
start = 0
ck = f"{args.out}/ckpt.pt"
if os.path.exists(ck):
    s = torch.load(ck, map_location=dev)
    model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
    sched.load_state_dict(s["sched"]); start = s["step"]; print("resumed", start)

t0 = time.time(); run = 0.0
for step in range(start, args.steps):
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = diff.loss(model, batch(args.bs))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - args.ema)
    run += loss.item() if step % 10 == 0 else 0
    if (step + 1) % 100 == 0:
        avg = run / 10; run = 0.0
        log.write(f"{step+1},{avg:.5f}\n"); log.flush()
        if (step + 1) % 1000 == 0:
            print(f"step {step+1} loss {avg:.4f} gn {gn:.2f} {(time.time()-t0)/(step+1-start)*1000:.0f}ms/it", flush=True)
    if (step + 1) % args.sample_every == 0 or step + 1 == args.steps:
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step + 1}, ck)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = diff.ddim_sample(ema, (64, 3, args.size, args.size), dev, steps=100)
        save_image(x.add(1).div(2), f"{args.out}/sample_{step+1:06d}.png", nrow=8)
