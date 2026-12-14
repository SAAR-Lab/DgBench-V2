from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRAPH_ARCHS = ("attn", "gatv2", "gcn", "sage", "gin", "gated", "gtbias", "learned")
ATTENTION_ARCHS = ("attn", "gatv2", "gtbias", "learned")
NEG = -1e4


class NodeEncoder(nn.Module):
    def __init__(self, f: int, d: int, kind: str = "linear"):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.net = nn.Linear(f, d)
        else:
            self.c1 = nn.Conv1d(1, d // 2, 3, padding=1)
            self.c2 = nn.Conv1d(d // 2, d, 3, padding=1)
            self.lin = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "linear":
            return self.net(x)
        b, k, f = x.shape
        z = F.gelu(self.c2(F.gelu(self.c1(x.reshape(b * k, 1, f))))).mean(-1)
        return self.lin(z).reshape(b, k, -1)


class Layer(nn.Module):
    def __init__(self, arch: str, k: int, d: int, p: float):
        super().__init__()
        self.arch, self.d = arch, d
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)
        self.weights: torch.Tensor | None = None
        self.capture = False
        if arch in ("attn", "gtbias", "learned"):
            self.q, self.kk, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        if arch == "gtbias":
            self.beta = nn.Parameter(torch.tensor(1.0))
        if arch == "gatv2":
            self.ws, self.wt, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            self.a = nn.Parameter(torch.randn(d) / math.sqrt(d))
        if arch in ("gcn", "sage", "gated"):
            self.v = nn.Linear(d, d)
        if arch == "gated":
            self.g = nn.Parameter(torch.full((k, k), 2.0))
        if arch == "gin":
            self.eps = nn.Parameter(torch.zeros(1))
        din = 2 * d if arch in ("attn", "gatv2", "sage", "gated", "gtbias", "learned") else d
        self.upd = nn.Sequential(nn.Linear(din, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d))

    def _keep(self, w: torch.Tensor) -> None:
        if self.capture:
            self.weights = w.detach().float().mean(0)

    def forward(self, h: torch.Tensor, a: torch.Tensor, an: torch.Tensor) -> torch.Tensor:
        x = self.ln(h)
        d = self.d
        mask = a > 0
        if self.arch in ("attn", "learned"):
            s = torch.einsum("bid,bjd->bij", self.q(x), self.kk(x)) / math.sqrt(d)
            if self.arch == "learned":
                w = torch.softmax(s.float() + torch.log(a.clamp_min(1e-6)), -1).to(x.dtype)
            else:
                w = torch.softmax(s.float().masked_fill(~mask, NEG), -1).to(x.dtype) * mask.to(x.dtype)
            self._keep(w)
            out = self.upd(torch.cat([x, torch.einsum("bij,bjd->bid", w, self.v(x))], -1))
        elif self.arch == "gtbias":
            s = torch.einsum("bid,bjd->bij", self.q(x), self.kk(x)) / math.sqrt(d) + self.beta * a
            w = torch.softmax(s.float(), -1).to(x.dtype)
            self._keep(w)
            out = self.upd(torch.cat([x, torch.einsum("bij,bjd->bid", w, self.v(x))], -1))
        elif self.arch == "gatv2":
            e = torch.einsum("bijd,d->bij", F.leaky_relu(self.ws(x).unsqueeze(2) + self.wt(x).unsqueeze(1), 0.2), self.a.to(x.dtype))
            w = torch.softmax(e.float().masked_fill(~mask, NEG), -1).to(x.dtype) * mask.to(x.dtype)
            self._keep(w)
            out = self.upd(torch.cat([x, torch.einsum("bij,bjd->bid", w, self.v(x))], -1))
        elif self.arch == "gcn":
            out = self.upd(torch.einsum("ij,bjd->bid", an.to(x.dtype), self.v(x)))
        elif self.arch == "sage":
            w = (a / a.sum(1, keepdim=True).clamp_min(1)).to(x.dtype)
            out = self.upd(torch.cat([x, torch.einsum("ij,bjd->bid", w, self.v(x))], -1))
        elif self.arch == "gated":
            w = (torch.sigmoid(self.g) * a / a.sum(1, keepdim=True).clamp_min(1)).to(x.dtype)
            out = self.upd(torch.cat([x, torch.einsum("ij,bjd->bid", w, self.v(x))], -1))
        else:
            out = self.upd((1 + self.eps) * x + torch.einsum("ij,bjd->bid", a.to(x.dtype), x))
        return h + self.drop(out)


class GraphZoo(nn.Module):
    def __init__(self, arch: str, a: np.ndarray, f: int, ncls: int, d: int = 64, layers: int = 2, p: float = 0.1, enc: str = "linear", topk: int | None = None):
        super().__init__()
        k = a.shape[0]
        self.arch = arch
        at = torch.tensor(np.asarray(a), dtype=torch.float32)
        at.fill_diagonal_(0)
        self.register_buffer("A", at)
        ai = at + torch.eye(k)
        dg = ai.sum(1)
        self.register_buffer("An", ai / torch.sqrt(dg[:, None] * dg[None, :]))
        self.node_id = nn.Parameter(torch.randn(k, d) * 0.1)
        self.enc = NodeEncoder(f, d, enc)
        self.layers = nn.ModuleList([Layer(arch, k, d, p) for _ in range(layers)])
        if arch == "learned":
            self.e1 = nn.Parameter(torch.randn(k, 16) * 0.3)
            self.e2 = nn.Parameter(torch.randn(k, 16) * 0.3)
            self.topk = topk or max(2, int(round(math.sqrt(k))))
        self.lnf = nn.LayerNorm(d)
        self.pool = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, ncls))

    def relation(self) -> torch.Tensor:
        return F.relu(torch.tanh(self.e1 @ self.e2.T - self.e2 @ self.e1.T))

    def adjacency(self) -> torch.Tensor:
        if self.arch != "learned":
            return self.A
        m = self.relation()
        thr = torch.topk(m, self.topk, -1).values[:, -1:]
        s = m * (m >= thr).float() + torch.eye(m.shape[0], device=m.device) * 1e-3
        return s / s.sum(1, keepdim=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.node_id.unsqueeze(0) + self.enc(x)
        a = self.adjacency()
        for layer in self.layers:
            h = layer(h, a, self.An)
        h = self.lnf(h)
        w = torch.softmax(self.pool(h).squeeze(-1).float(), -1).to(h.dtype)
        return self.head(torch.einsum("bn,bnd->bd", w, h))

    @torch.no_grad()
    def edge_scores(self, x: torch.Tensor) -> np.ndarray | None:
        if self.arch == "learned":
            m = self.relation()
            return (m + m.T).float().cpu().numpy()
        if self.arch not in ATTENTION_ARCHS:
            return None
        for layer in self.layers:
            layer.capture = True
        self(x)
        out = torch.stack([layer.weights for layer in self.layers]).mean(0)
        for layer in self.layers:
            layer.capture, layer.weights = False, None
        return out.cpu().numpy()


class FTTransformer(nn.Module):
    def __init__(self, k: int, f: int, ncls: int, d: int = 64, layers: int = 2, p: float = 0.1, heads: int = 4):
        super().__init__()
        self.w = nn.Parameter(torch.randn(k, f, d) / math.sqrt(f))
        self.b = nn.Parameter(torch.zeros(k, d))
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        heads = heads if d % heads == 0 else 1
        self.blocks = nn.ModuleList(
            [nn.TransformerEncoderLayer(d, heads, 2 * d, p, activation="gelu", batch_first=True, norm_first=True) for _ in range(layers)]
        )
        self.ln = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(d, ncls))

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.einsum("bkf,kfd->bkd", x, self.w.to(x.dtype)) + self.b.to(x.dtype)
        return torch.cat([self.cls.expand(len(x), -1, -1).to(t.dtype), t], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tokens(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln(h[:, 0]))

    @torch.no_grad()
    def edge_scores(self, x: torch.Tensor) -> np.ndarray:
        h = self.tokens(x)
        acc = []
        for blk in self.blocks:
            z = blk.norm1(h)
            _, w = blk.self_attn(z, z, z, need_weights=True, average_attn_weights=True)
            acc.append(w.float().mean(0)[1:, 1:])
            h = blk(h)
        return torch.stack(acc).mean(0).cpu().numpy()


class MLP(nn.Module):
    def __init__(self, fin: int, ncls: int, d: int = 256, layers: int = 2, p: float = 0.2):
        super().__init__()
        mods: list[nn.Module] = [nn.Flatten()]
        w = fin
        for _ in range(layers):
            mods += [nn.Linear(w, d), nn.GELU(), nn.Dropout(p)]
            w = d
        self.f = nn.Sequential(*mods, nn.Linear(w, ncls))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)


class TCN(nn.Module):
    def __init__(self, k: int, ncls: int, d: int = 64, p: float = 0.1, layers: int = 2):
        super().__init__()
        mods: list[nn.Module] = []
        c = k
        for i in range(layers):
            mods += [nn.Conv1d(c, d, 3, padding=2**i, dilation=2**i), nn.GELU(), nn.Dropout(p)]
            c = d
        self.net = nn.Sequential(*mods)
        self.head = nn.Linear(d, ncls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x).mean(-1))


class LSTMNet(nn.Module):
    def __init__(self, k: int, ncls: int, d: int = 64, p: float = 0.1, layers: int = 1):
        super().__init__()
        self.rnn = nn.LSTM(k, d, layers, batch_first=True, dropout=p if layers > 1 else 0.0)
        self.head = nn.Linear(d, ncls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o, _ = self.rnn(x.transpose(1, 2))
        return self.head(o[:, -1])


def build(model: str, a: np.ndarray, f: int, ncls: int, cfg: dict, enc: str = "linear") -> nn.Module:
    k = a.shape[0]
    if model in GRAPH_ARCHS:
        return GraphZoo(model, a, f, ncls, d=cfg["d"], layers=cfg["layers"], p=cfg["p"], enc=enc)
    if model == "ftt":
        return FTTransformer(k, f, ncls, d=cfg["d"], layers=cfg["layers"], p=cfg["p"])
    if model == "mlp":
        return MLP(k * f, ncls, d=4 * cfg["d"], layers=cfg["layers"], p=cfg["p"])
    if model == "tcn":
        return TCN(k, ncls, d=cfg["d"], p=cfg["p"], layers=max(2, cfg["layers"]))
    if model == "lstm":
        return LSTMNet(k, ncls, d=cfg["d"], p=cfg["p"], layers=min(2, cfg["layers"]))
    raise ValueError(model)


GRAPH_FREE = ("ftt", "mlp", "tcn", "lstm", "learned")
