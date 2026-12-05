"""Stripe-Aware Attention network (Wu et al., IEEE TMM 2025, doi 10.1109/TMM.2025.3535366), our PyTorch version.

No code was published with the paper, so this follows its Sec. III / Fig. 2:
  Model     Y = X + N + S, S = column stripes
  Dn        5 conv3x3 (LeakyReLU after the first 4, Tanh after the last) + global skip -> X* = X + S
  Ds        conv -> 3 SAB -> conv+LReLU -> conv+Tanh, + global skip -> X
  SAB       branch A: 2 Resblocks; branch B: conv -> CSA -> conv; outputs concatenated (+ 1x1 fuse, ours)
  CSA       attention along each column only: Q [BW,H,C], K [BW,C,H], A = softmax(QK) [BW,H,H],
            E = conv_{C->4C}(V A) + F
  Loss      L1(Dn(Y), X + S) + L1(Ds(Dn(Y)), X)
Channel widths are not given in the paper; we use 4C = 64, C = 16.
"""
import torch
import torch.nn as nn


def lrelu():
    return nn.LeakyReLU(0.2)


class CSA(nn.Module):
    def __init__(self, c4=64, c=16):
        super().__init__()
        self.q, self.k, self.v = (nn.Conv2d(c4, c, 1) for _ in range(3))
        self.out = nn.Conv2d(c, c4, 1)
        self.scale = c ** -0.5

    def forward(self, f):
        B, _, H, W = f.shape
        col = lambda t: t.permute(0, 3, 1, 2).reshape(B * W, -1, H)  # noqa: E731  [BW, C, H]
        q, k, v = col(self.q(f)), col(self.k(f)), col(self.v(f))
        a = torch.softmax(q.transpose(1, 2) @ k * self.scale, -1)          # [BW, H, H]
        e = (v @ a.transpose(1, 2)).view(B, W, -1, H).permute(0, 2, 3, 1)  # back to [B, C, H, W]
        return self.out(e) + f


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), lrelu(), nn.Conv2d(c, c, 3, padding=1), lrelu(),
                                  nn.Conv2d(c, c, 3, padding=1))
        self.act = lrelu()

    def forward(self, x):
        return self.act(x + self.body(x))


class SAB(nn.Module):
    def __init__(self, c4=64, c=16):
        super().__init__()
        self.a = nn.Sequential(Res(c4), Res(c4))
        self.b = nn.Sequential(nn.Conv2d(c4, c4, 3, padding=1), CSA(c4, c), nn.Conv2d(c4, c4, 3, padding=1))
        self.fuse = nn.Conv2d(2 * c4, c4, 1)

    def forward(self, x):
        return self.fuse(torch.cat([self.a(x), self.b(x)], 1))


class StripeAware(nn.Module):
    def __init__(self, c4=64, c=16, blocks=3):
        super().__init__()
        layers = []
        for i in range(5):
            layers += [nn.Conv2d(1 if i == 0 else c4, 1 if i == 4 else c4, 3, padding=1), nn.Tanh() if i == 4 else lrelu()]
        self.dn = nn.Sequential(*layers)
        self.ds = nn.Sequential(nn.Conv2d(1, c4, 3, padding=1), *[SAB(c4, c) for _ in range(blocks)],
                                nn.Conv2d(c4, c4, 3, padding=1), lrelu(), nn.Conv2d(c4, 1, 3, padding=1), nn.Tanh())

    def forward(self, y, both=False):
        xs = y + self.dn(y)       # denoised, stripes kept
        x = xs + self.ds(xs)      # stripes removed
        return (xs, x) if both else x

    @staticmethod
    def loss(model, y, clean, stripes):
        xs, x = model(y, both=True)
        return (xs - (clean + stripes)).abs().mean() + (x - clean).abs().mean()


def _self_test():
    torch.manual_seed(0)
    m = CSA(8, 4)
    f = torch.randn(2, 8, 6, 5)
    # attention stays inside a column: changing column 0 must not change any other column
    g = f.clone()
    g[..., 0] += 1
    d = (m(f) - m(g)).abs().amax((0, 1, 2))
    assert d[0] > 0 and d[1:].max() < 1e-6
    net = StripeAware(16, 4)
    y = torch.rand(1, 1, 20, 24)
    StripeAware.loss(net, y, y, torch.zeros_like(y)).backward()
    print("stripe-aware self-test ok,", sum(p.numel() for p in StripeAware().parameters()), "params")


if __name__ == "__main__":
    _self_test()
