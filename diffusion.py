"""Denoising diffusion probabilistic model (DDPM, Ho et al. 2020) implemented from scratch.

Contains: sinusoidal time embedding, a UNet noise predictor with residual blocks and
self-attention, the forward (q) noising process, the epsilon-prediction training loss,
and ancestral DDPM sampling plus deterministic DDIM sampling.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- UNet
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, dropout):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(tdim, cout)
        self.norm2 = nn.GroupNorm(32, cout)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.conv2.weight); nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(32, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.heads = heads

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        h = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(h.transpose(-1, -2).reshape(B, C, H, W))


class UNet(nn.Module):
    def __init__(self, ch=128, ch_mult=(1, 2, 2, 2), num_res=2, attn_res=(16,), dropout=0.1, img_size=64):
        super().__init__()
        tdim = ch * 4
        self.ch = ch
        self.temb = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.conv_in = nn.Conv2d(3, ch, 3, padding=1)
        self.down = nn.ModuleList()
        chans, cur, res = [ch], ch, img_size
        for i, m in enumerate(ch_mult):
            for _ in range(num_res):
                self.down.append(ResBlock(cur, ch * m, tdim, dropout)); cur = ch * m
                if res in attn_res: self.down.append(AttnBlock(cur))
                chans.append(cur)
            if i != len(ch_mult) - 1:
                self.down.append(nn.Conv2d(cur, cur, 3, stride=2, padding=1)); chans.append(cur); res //= 2
        self.mid = nn.ModuleList([ResBlock(cur, cur, tdim, dropout), AttnBlock(cur), ResBlock(cur, cur, tdim, dropout)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(ch_mult))):
            for _ in range(num_res + 1):
                self.up.append(ResBlock(cur + chans.pop(), ch * m, tdim, dropout)); cur = ch * m
                if res in attn_res: self.up.append(AttnBlock(cur))
            if i != 0:
                self.up.append(nn.Upsample(scale_factor=2, mode="nearest"))
                self.up.append(nn.Conv2d(cur, cur, 3, padding=1)); res *= 2
        self.out = nn.Sequential(nn.GroupNorm(32, cur), nn.SiLU(), nn.Conv2d(cur, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.ch))
        h = self.conv_in(x); hs = [h]
        for m in self.down:
            h = m(h, temb) if isinstance(m, ResBlock) else m(h)
            if not isinstance(m, AttnBlock): hs.append(h)
            else: hs[-1] = h
        for m in self.mid:
            h = m(h, temb) if isinstance(m, ResBlock) else m(h)
        for m in self.up:
            if isinstance(m, ResBlock): h = m(torch.cat([h, hs.pop()], 1), temb)
            else: h = m(h)
        return self.out(h)


# ------------------------------------------------------------------------ Diffusion
class GaussianDiffusion(nn.Module):
    def __init__(self, T=1000, beta_1=1e-4, beta_T=0.02):
        super().__init__()
        self.T = T
        betas = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
        alphas = 1 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        reg = lambda n, v: self.register_buffer(n, v.float())
        reg("betas", betas)
        reg("abar", abar)
        reg("sqrt_abar", abar.sqrt())
        reg("sqrt_1m_abar", (1 - abar).sqrt())
        # posterior q(x_{t-1} | x_t, x_0)
        reg("post_var", betas * (1 - abar_prev) / (1 - abar))
        reg("post_c0", betas * abar_prev.sqrt() / (1 - abar))
        reg("post_ct", (1 - abar_prev) * alphas.sqrt() / (1 - abar))

    @staticmethod
    def _g(a, t):
        return a[t][:, None, None, None]

    def q_sample(self, x0, t, noise):
        return self._g(self.sqrt_abar, t) * x0 + self._g(self.sqrt_1m_abar, t) * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    @torch.no_grad()
    def ddpm_sample(self, model, shape, device):
        x = torch.randn(shape, device=device)
        for i in reversed(range(self.T)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = model(x, t).float()
            x0 = ((x - self._g(self.sqrt_1m_abar, t) * eps) / self._g(self.sqrt_abar, t)).clamp(-1, 1)
            mean = self._g(self.post_c0, t) * x0 + self._g(self.post_ct, t) * x
            x = mean + (self._g(self.post_var, t).sqrt() * torch.randn_like(x) if i > 0 else 0)
        return x

    @torch.no_grad()
    def ddim_sample(self, model, shape, device, steps=100, eta=0.0):
        ts = torch.linspace(self.T - 1, 0, steps, device=device).long()
        x = torch.randn(shape, device=device)
        for j, i in enumerate(ts):
            t = torch.full((shape[0],), int(i), device=device, dtype=torch.long)
            eps = model(x, t).float()
            a = self.abar[i]
            a_prev = self.abar[ts[j + 1]] if j + 1 < len(ts) else torch.tensor(1.0, device=device)
            x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            sigma = eta * ((1 - a_prev) / (1 - a) * (1 - a / a_prev)).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps + sigma * torch.randn_like(x)
        return x
