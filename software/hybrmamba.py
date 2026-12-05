"""HybrMamba (Zhang et al., IEEE Sensors J. 2026, doi 10.1109/JSEN.2026.3729000), our PyTorch implementation.

No code was published with the paper, so this follows its Sec. III (Figs. 1-5, Eqs. 1-22):
  GPH    3x3 median prior, gate M = sigmoid(conv3x3([I, med])), I_gph = M*med + (1-M)*I        (Eqs. 4-5)
  F0 = conv3x3(I_gph); N HybrMamba blocks; I_out = I_gph + conv3x3(F_deep)                     (Eqs. 1-3)
  block  LayerNorm -> SFG gate G (rFFT amplitude weighting, 1x1-LReLU-1x1-sigmoid)             (Eqs. 6-9)
                   -> GSC: Linear, DWConv3x3, SiLU, SS2D (4-direction scan), Linear            (Eq. 10)
                   -> LCE: Linear, DWConv3x3, GELU, Linear                                     (Eq. 14)
         CFA: conv1x1([GSC*G, LCE*(1-G)]) then channel attention (C x C) + residual           (Eqs. 15-22)
Choices the paper leaves open (marked "ours"): the SFG weight sigma(A) uses a learnable per-channel scale,
the SSM decay is one value per channel (Mamba-2 style) so the scan can run in chunks on a CPU, and the
LayerNorm is over channels. The paper uses C=60, N=6 on a GPU; we train a smaller copy (see train_dl.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def median3(x):
    p = F.pad(x, (1, 1, 1, 1), mode="reflect")
    return p.unfold(2, 3, 1).unfold(3, 3, 1).reshape(*x.shape, 9).median(-1).values


class GPH(nn.Module):
    def __init__(self, ch=3):
        super().__init__()
        self.gate = nn.Conv2d(2 * ch, ch, 3, padding=1)

    def forward(self, x):
        med = median3(x)
        m = torch.sigmoid(self.gate(torch.cat([x, med], 1)))
        return m * med + (1 - m) * x


def ssm_scan(x, dt, a, b, c, chunk=None):
    """y_t = sum_{s<=t} exp(L_t - L_s) dt_s x_s (c_t . b_s),  L_t = sum_{r<=t} dt_r a  (a < 0).
    x, dt: [B, D, L]; a: [D]; b, c: [B, N, L]. Exact; done in chunks so memory stays small."""
    B, D, L = x.shape
    chunk = chunk or (16 if L <= 4096 else 64)  # small chunks are fastest for training crops
    pad = (-L) % chunk
    if pad:
        x, dt = F.pad(x, (0, pad)), F.pad(dt, (0, pad))
        b, c = F.pad(b, (0, pad)), F.pad(c, (0, pad))
    k = (L + pad) // chunk
    x, dt = x.view(B, D, k, chunk), dt.view(B, D, k, chunk)
    b, c = b.view(B, -1, k, chunk), c.view(B, -1, k, chunk)
    logd = torch.cumsum(dt * a.view(1, D, 1, 1), -1)                       # [B,D,k,T], decreasing
    seg = logd.unsqueeze(-1) - logd.unsqueeze(-2)                           # [B,D,k,T(t),T(s)]
    causal = torch.ones(chunk, chunk, dtype=torch.bool, device=x.device).tril()
    decay = torch.exp(seg.masked_fill(~causal, -torch.inf))
    cb = torch.einsum("bnkt,bnks->bkts", c, b)                              # [B,k,T,T]
    y = ((decay * cb.unsqueeze(1)) @ (dt * x).unsqueeze(-1)).squeeze(-1)   # inside each chunk
    # state carried between chunks: h_i = sum_{j<i} exp(decay of chunks j+1..i-1) * add_j, solved in one go
    to_end = torch.exp(logd[..., -1:] - logd)                               # [B,D,k,T]
    add = torch.einsum("bdkt,bnkt->bdkn", to_end * dt * x, b)                # [B,D,k,N]
    last = logd[..., -1]                                                    # [B,D,k]
    if k <= 512:  # h_i = sum_{j<i} exp(decay of chunks j+1..i-1) * add_j, as one matrix product
        csum = torch.cumsum(last, -1)
        m = (csum - last).unsqueeze(-1) - csum.unsqueeze(-2)                # [B,D,k(i),k(j)]
        m = torch.exp(m.masked_fill(~torch.ones(k, k, dtype=torch.bool, device=x.device).tril(-1), -torch.inf))
        hs = m @ add                                                        # state at the start of each chunk
    else:  # long sequences (full frames): step through the chunks, the matrix would not fit
        h, hs = x.new_zeros(add[:, :, 0].shape), []
        for i in range(k):
            hs.append(h)
            h = torch.exp(last[:, :, i]).unsqueeze(-1) * h + add[:, :, i]
        hs = torch.stack(hs, 2)
    y = y + torch.exp(logd) * torch.einsum("bdkn,bnkt->bdkt", hs, c)
    return y.reshape(B, D, -1)[..., :L]


class SS2D(nn.Module):
    """Four scan directions (rows, columns, and both reversed), one selective SSM each, summed."""

    def __init__(self, d, n=8):
        super().__init__()
        self.n = n
        self.proj = nn.ModuleList(nn.Conv1d(d, d + 2 * n, 1) for _ in range(4))  # dt, B, C from the input
        self.a_log = nn.Parameter(torch.log(torch.linspace(1, 8, d)).repeat(4, 1))
        self.dskip = nn.Parameter(torch.ones(4, d))

    def forward(self, x):
        B, D, H, W = x.shape
        seqs = [x.flatten(2), x.transpose(2, 3).flatten(2)]
        seqs += [s.flip(-1) for s in seqs]
        out = 0
        for i, s in enumerate(seqs):
            dt, b, c = self.proj[i](s).split([D, self.n, self.n], 1)
            y = ssm_scan(s, F.softplus(dt), -torch.exp(self.a_log[i]), b, c) + self.dskip[i].view(1, D, 1) * s
            if i >= 2:
                y = y.flip(-1)
            out = out + (y.view(B, D, H, W) if i % 2 == 0 else y.view(B, D, W, H).transpose(2, 3))
        return out


class SFG(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(1, c, 1, 1))  # ours: W_f = sigmoid(s * A)
        self.gen = nn.Sequential(nn.Conv2d(c, c // r, 1), nn.LeakyReLU(0.2), nn.Conv2d(c // r, c, 1), nn.Sigmoid())

    def forward(self, x):
        X = torch.fft.rfft2(x, norm="ortho")
        w = torch.sigmoid(torch.exp(self.scale) * X.abs())
        y = torch.fft.irfft2(X * w, s=x.shape[-2:], norm="ortho")
        return self.gen(y)


class CFA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.compress = nn.Conv2d(2 * c, c, 1)
        self.qkv = nn.Sequential(nn.Conv2d(c, 3 * c, 1), nn.Conv2d(3 * c, 3 * c, 3, padding=1, groups=3 * c))
        self.tau = nn.Parameter(torch.ones(1))
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, g, l):
        f = self.compress(torch.cat([g, l], 1))
        B, C, H, W = f.shape
        q, k, v = self.qkv(f).flatten(2).chunk(3, 1)                       # [B,C,HW] each
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        a = torch.softmax(k @ q.transpose(1, 2) * self.tau, -1)            # [B,C,C], Eq. 20
        return self.out((a @ v).view(B, C, H, W)) + f


class Block(nn.Module):
    def __init__(self, c, expand=1, n=8):
        super().__init__()
        d = c * expand
        self.norm = nn.GroupNorm(1, c)  # LayerNorm over (C,H,W) per image; ours
        self.sfg = SFG(c)
        self.gsc_in = nn.Sequential(nn.Conv2d(c, d, 1), nn.Conv2d(d, d, 3, padding=1, groups=d), nn.SiLU())
        self.ss2d, self.gsc_out = SS2D(d, n), nn.Conv2d(d, c, 1)
        self.lce = nn.Sequential(nn.Conv2d(c, d, 1), nn.Conv2d(d, d, 3, padding=1, groups=d), nn.GELU(),
                                 nn.Conv2d(d, c, 1))
        self.cfa = CFA(c)

    def forward(self, f):
        x = self.norm(f)
        g = self.sfg(x)
        gsc = self.gsc_out(self.ss2d(self.gsc_in(x)))
        return f + self.cfa(gsc * g, self.lce(x) * (1 - g))


class HybrMamba(nn.Module):
    def __init__(self, c=60, blocks=6, n=8):
        super().__init__()
        self.gph = GPH(3)
        self.head = nn.Conv2d(3, c, 3, padding=1)
        self.body = nn.Sequential(*[Block(c, n=n) for _ in range(blocks)])
        self.tail = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, y):
        """y: [B,1,H,W] -> [B,1,H,W]. The single channel is copied to 3, as in the paper; we return their mean."""
        x = self.gph(y.expand(-1, 3, -1, -1))
        return (x + self.tail(self.body(self.head(x)))).mean(1, keepdim=True)


def _self_test():
    torch.manual_seed(0)
    B, D, N, L = 2, 3, 4, 50
    x, dt = torch.randn(B, D, L), F.softplus(torch.randn(B, D, L))
    a, b, c = -torch.rand(D) - 0.1, torch.randn(B, N, L), torch.randn(B, N, L)
    h, ref = torch.zeros(B, D, N), []
    for t in range(L):  # plain recurrence, Eqs. 11-13
        h = torch.exp(dt[:, :, t] * a).unsqueeze(-1) * h + (dt[:, :, t] * x[:, :, t]).unsqueeze(-1) * b[:, None, :, t]
        ref.append((h * c[:, None, :, t]).sum(-1))
    ref = torch.stack(ref, -1)
    for ch in (1, 7, 16, 64):
        assert torch.allclose(ssm_scan(x, dt, a, b, c, chunk=ch), ref, atol=1e-4), ch
    m = HybrMamba(c=8, blocks=1)
    y = torch.rand(1, 1, 20, 24)
    out = m(y)
    assert out.shape == y.shape
    out.mean().backward()
    print("hybrmamba self-test ok,", sum(p.numel() for p in HybrMamba().parameters()), "params at paper size")


if __name__ == "__main__":
    _self_test()
