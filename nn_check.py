"""Memorization check: pixel-space (64x64, [0,1]) nearest-neighbour RMS distance from each generated image to the
training set, compared with each training image's distance to its nearest *other* training image. Near-blank
patches (pixel std < 0.05) are excluded because they are trivially close to any blank patch."""
import glob, json, numpy as np, torch
from PIL import Image
from torchvision.utils import save_image
DEV = "cuda" if torch.cuda.mem_get_info()[0] > 3e9 else "cpu"; torch.set_num_threads(12)
fs = sorted(glob.glob("data/data/Histopathology/*"))
real = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB").resize((64, 64), Image.BICUBIC)) for f in fs])).permute(0, 3, 1, 2).float().div(255).to(DEV)
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "ddim100_n5000"
gen = torch.load(f"runs/ddpm64/eval_{TAG}/samples.pt").float().div(255).to(DEV)
R, G = real.flatten(1), gen.flatten(1)
D = np.sqrt(R.shape[1])
dg, ig = (torch.cdist(G, R) / D).min(1)
drr = torch.cdist(R, R) / D; drr.fill_diagonal_(float("inf")); dr, ir = drr.min(1)
tex_g, tex_r = G.std(1) > 0.05, R.std(1) > 0.05
q = lambda x: {str(p): round(float(x.quantile(p)), 4) for p in [0.01, 0.05, 0.5]}
res = {"frac_textured_gen": float(tex_g.float().mean()), "frac_textured_train": float(tex_r.float().mean()),
       "gen_to_train_textured": q(dg[tex_g]), "train_to_train_textured": q(dr[tex_r]),
       "train_near_duplicates(<0.02)": int((dr < 0.02).sum()),
       "gen_textured_closer_than_train_1pct": float((dg[tex_g] < dr[tex_r].quantile(0.01)).float().mean())}
print(json.dumps(res, indent=1))
json.dump(res, open(f"runs/ddpm64/nn_check_{TAG}.json", "w"), indent=1)
# figure: the 8 textured generated images closest to the training set (top) and their nearest training images (bottom)
idx = torch.nonzero(tex_g).squeeze(1); sel = idx[dg[idx].argsort()[:8]]
print("closest textured dists", [round(float(x), 4) for x in dg[sel]])
save_image(torch.cat([gen[sel], real[ig[sel]]]), f"runs/ddpm64/nn_closest_textured_{TAG}.png", nrow=8, padding=2, pad_value=1.0)
# and 8 random textured generated images with their nearest neighbours
g = torch.Generator().manual_seed(0); sel = idx[torch.randperm(len(idx), generator=g)[:8].to(idx.device)]
save_image(torch.cat([gen[sel], real[ig[sel]]]), f"runs/ddpm64/nn_random_textured_{TAG}.png", nrow=8, padding=2, pad_value=1.0)
