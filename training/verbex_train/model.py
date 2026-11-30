"""Float / quantization-aware PyTorch twin of the integer engine (crates/verbex-core/src/model.rs).

Every `Observer` sits exactly where the integer engine requantizes to int8, so
the exporter can derive each fixed-point multiplier from observed scales. Keep
the two files in lockstep: same blocks, same order, same quantization points.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

LOGIT_RES = 16  # integer logit units per nat (exp LUT resolution)


@dataclass
class Config:
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    d_local: int = 128
    n_heads_local: int = 4
    d_ff_local: int = 512
    n_local: int = 2
    n_global: int = 12
    n_field: int = 4
    window: int = 64
    p_max: int = 8
    ngram_min: int = 3
    ngram_max: int = 5
    buckets: int = 65536
    max_span: int = 256
    max_doc_bytes: int = 8192
    max_query_bytes: int = 512

    @staticmethod
    def tiny() -> "Config":
        return Config(d_model=32, n_heads=4, d_ff=64, d_local=16, n_heads_local=2, d_ff_local=32, n_local=1, n_global=2, n_field=1, window=8,
                      p_max=8, ngram_min=3, ngram_max=4, buckets=257, max_span=64,
                      max_doc_bytes=65536, max_query_bytes=256)

    @staticmethod
    def small() -> "Config":
        """~5M-parameter research config: trains in minutes, used for the synth experiments."""
        return Config(d_model=128, n_heads=4, d_ff=384, d_local=64, n_heads_local=2, d_ff_local=192, n_local=2,
                      n_global=4, n_field=2, window=32, p_max=8, ngram_min=3, ngram_max=5, buckets=8191,
                      max_span=64, max_doc_bytes=4096, max_query_bytes=256)

    @staticmethod
    def medium() -> "Config":
        """~4x small: the pretraining scaling step (E6)."""
        return Config(d_model=256, n_heads=8, d_ff=768, d_local=128, n_heads_local=4, d_ff_local=384, n_local=2,
                      n_global=6, n_field=2, window=32, p_max=8, ngram_min=3, ngram_max=5, buckets=16381,
                      max_span=64, max_doc_bytes=4096, max_query_bytes=256)

    @property
    def n_ngrams(self) -> int:
        return self.ngram_max + 1 - self.ngram_min

    def to_dict(self) -> dict:
        return asdict(self)


def fake_quant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Symmetric int8 fake quantization with a straight-through estimator."""
    q = torch.clamp(torch.round(x / scale), -127, 127) * scale
    return x + (q - x).detach()


class Observer(nn.Module):
    """Tracks the activation range (EMA of absmax); fake-quantizes when `qat`."""

    def __init__(self, momentum: float = 0.01):
        super().__init__()
        self.momentum = momentum
        self.qat = False
        self.register_buffer("absmax", torch.zeros(()))
        self.register_buffer("seen", torch.zeros((), dtype=torch.bool))

    @property
    def scale(self) -> torch.Tensor:
        return torch.clamp(self.absmax, min=1e-8) / 127.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.numel() > 0:
            with torch.no_grad():
                m = x.detach().abs().amax()
                if not bool(self.seen):
                    self.absmax.copy_(m)
                    self.seen.fill_(True)
                else:
                    self.absmax.mul_(1 - self.momentum).add_(self.momentum * m)
        return fake_quant(x, self.scale) if self.qat else x


class QLinear(nn.Linear):
    """Linear with per-output-channel symmetric int8 weight fake-quant."""

    qat = False

    def weight_scale(self) -> torch.Tensor:
        return torch.clamp(self.weight.detach().abs().amax(dim=1), min=1e-8) / 127.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant(self.weight, self.weight_scale()[:, None]) if self.qat else self.weight
        return F.linear(x, w, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.g


class Block(nn.Module):
    """Pre-norm block; observers mirror the engine's requantization points."""

    def __init__(self, d: int, n_heads: int, d_ff: int):
        super().__init__()
        self.d, self.h = d, n_heads
        self.norm1 = RMSNorm(d)
        self.wq, self.wk, self.wv, self.wo = (QLinear(d, d) for _ in range(4))
        self.norm2 = RMSNorm(d)
        self.ff1 = QLinear(d, d_ff)
        self.ff2 = QLinear(d_ff, d)
        names = ["n1", "q", "k", "v", "attn", "wo", "add1", "n2", "ff1", "gelu", "ff2", "add2"]
        self.obs = nn.ModuleDict({n: Observer() for n in names})

    def forward(self, x, allowed, kv=None):
        """x: [B,T,d]; allowed: bool [B,T,S] (query i may attend key j); kv: [B,S,d] or None."""
        o = self.obs
        B, T, d = x.shape
        dh = d // self.h
        xn = o["n1"](self.norm1(x))
        src = xn if kv is None else kv
        q = o["q"](self.wq(xn)).view(B, T, self.h, dh).transpose(1, 2)
        k = o["k"](self.wk(src)).view(B, -1, self.h, dh).transpose(1, 2)
        v = o["v"](self.wv(src)).view(B, -1, self.h, dh).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
        logits = logits.masked_fill(~allowed[:, None], float("-inf"))
        p = torch.softmax(logits, dim=-1).nan_to_num(0.0)
        a = o["attn"]((p @ v).transpose(1, 2).reshape(B, T, d))
        x = o["add1"](x + o["wo"](self.wo(a)))
        f = o["gelu"](F.gelu(o["ff1"](self.ff1(o["n2"](self.norm2(x))))))
        return o["add2"](x + o["ff2"](self.ff2(f)))


class VerbexModel(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        d, dl = c.d_model, c.d_local
        self.emb_byte = nn.Embedding(256, dl)
        self.emb_hash = nn.Embedding(c.n_ngrams * c.buckets, dl)
        nn.init.normal_(self.emb_byte.weight, std=0.5)
        nn.init.normal_(self.emb_hash.weight, std=0.5)
        self.local = nn.ModuleList(Block(dl, c.n_heads_local, c.d_ff_local) for _ in range(c.n_local))
        self.patch_in = QLinear(dl, d)
        self.glob = nn.ModuleList(Block(d, c.n_heads, c.d_ff) for _ in range(c.n_global))
        self.global_norm = RMSNorm(d)
        self.refine = QLinear(d, dl)
        self.byte_norm = RMSNorm(dl)
        self.field_in = QLinear(dl, d)
        self.field = nn.ModuleList(Block(d, c.n_heads, c.d_ff) for _ in range(c.n_field))
        self.field_norm = RMSNorm(d)
        self.start_q = QLinear(d, dl)
        self.end_q = QLinear(d, dl)
        self.choice_q = QLinear(d, d)
        self.cand_in = QLinear(dl, d)
        self.null_w = nn.Parameter(torch.zeros(d))
        self.null_b = nn.Parameter(torch.zeros(()))
        # Choices get their own null head (span and choice logits live on very
        # different scales) and a grounding path: each candidate is matched
        # against the document's byte states, so a choice needs evidence in the
        # text the same way a span does.
        self.null_c_w = nn.Parameter(torch.zeros(d))
        self.null_c_b = nn.Parameter(torch.zeros(()))
        self.ground_c = QLinear(d, dl)
        self.ground_f = QLinear(d, dl)
        names = ["emb", "patch_in", "gn", "refine", "radd", "bn", "field_in", "fn", "se", "cq", "ci", "gc", "gf", "g"]
        self.obs = nn.ModuleDict({n: Observer() for n in names})
        self.qat = False

    # -- QAT switch ---------------------------------------------------------
    def set_qat(self, on: bool = True) -> None:
        self.qat = on
        for m in self.modules():
            if isinstance(m, (Observer, QLinear)):
                m.qat = on

    def emb_scale(self) -> torch.Tensor:
        m = torch.maximum(self.emb_byte.weight.detach().abs().amax(), self.emb_hash.weight.detach().abs().amax())
        return torch.clamp(m, min=1e-8) / 127.0

    # -- encoders -------------------------------------------------------------
    def local_encode(self, ids, ngrams, mask):
        """ids [B,T] long; ngrams [B,K,T] long (-1 = none); mask [B,T] bool."""
        c = self.c
        wb, wh = self.emb_byte.weight, self.emb_hash.weight
        if self.qat:
            s = self.emb_scale()
            wb, wh = fake_quant(wb, s), fake_quant(wh, s)
        x = F.embedding(ids, wb)
        for k in range(c.n_ngrams):
            g = ngrams[:, k]
            e = F.embedding((g.clamp(min=0) + k * c.buckets), wh)
            x = x + e * (g >= 0).unsqueeze(-1)
        x = self.obs["emb"](x)
        T = ids.shape[1]
        pos = torch.arange(T, device=ids.device)
        near = (pos[:, None] - pos[None, :]).abs() <= c.window
        allowed = near[None] & mask[:, None, :]
        for b in self.local:
            x = b(x, allowed)
        return x

    @staticmethod
    def masked_mean(x, mask):
        m = mask.unsqueeze(-1).to(x.dtype)
        return (x * m).sum(1) / m.sum(1).clamp(min=1)

    def encode_doc(self, ids, ngrams, patch_idx, n_patches):
        """Single document. ids [T]; ngrams [K,T]; patch_idx [T] long. Returns (bytes [T,d], patches [P,d])."""
        T = ids.shape[0]
        if T == 0:  # engine: empty document -> no bytes, no patches, all leaves null
            return (torch.zeros(0, self.c.d_local, device=ids.device),
                    torch.zeros(0, self.c.d_model, device=ids.device))
        x = self.local_encode(ids[None], ngrams[None], torch.ones(1, T, dtype=torch.bool, device=ids.device))[0]
        dl = x.shape[-1]
        sums = torch.zeros(n_patches, dl, device=x.device).index_add_(0, patch_idx, x)
        counts = torch.zeros(n_patches, device=x.device).index_add_(0, patch_idx, torch.ones(T, device=x.device))
        p = self.obs["patch_in"](self.patch_in(sums / counts.clamp(min=1)[:, None]))[None]
        full = torch.ones(1, n_patches, n_patches, dtype=torch.bool, device=x.device)
        for b in self.glob:
            p = b(p, full)
        pn = self.obs["gn"](self.global_norm(p[0]))
        back = self.obs["refine"](self.refine(pn))
        r = self.obs["radd"](x + back[patch_idx])
        return self.obs["bn"](self.byte_norm(r)), pn

    def encode_docs(self, ids, ngrams, mask, patch_idx, n_patches):
        """Batched `encode_doc` for pretraining. ids/mask/patch_idx [B,T] (patch_idx
        is per document), ngrams [B,K,T], n_patches: list of B ints.
        Returns byte states [B,T,dl] and patch states [B,P,d] (padded)."""
        B, T = ids.shape
        dev = ids.device
        x = self.local_encode(ids, ngrams, mask)
        dl = x.shape[-1]
        P = max(1, max(n_patches))
        flat = patch_idx + torch.arange(B, device=dev)[:, None] * P
        sel = flat[mask]
        sums = torch.zeros(B * P, dl, device=dev, dtype=x.dtype).index_add_(0, sel, x[mask])
        counts = torch.zeros(B * P, device=dev, dtype=x.dtype).index_add_(0, sel, torch.ones_like(sel, dtype=x.dtype))
        p = self.obs["patch_in"](self.patch_in((sums / counts.clamp(min=1)[:, None]).view(B, P, dl)))
        pmask = torch.arange(P, device=dev)[None] < torch.tensor(n_patches, device=dev)[:, None]
        allowed = pmask[:, None, :].expand(B, P, P)
        for b in self.glob:
            p = b(p, allowed)
        pn = self.obs["gn"](self.global_norm(p))
        back = self.obs["refine"](self.refine(pn)).reshape(B * P, dl)
        r = self.obs["radd"](x + back[flat])
        return self.obs["bn"](self.byte_norm(r)), pn

    def encode_fields(self, q_ids, q_ngrams, q_mask, patches):
        """q_*: [L,Tq] batch of leaf queries; patches [P,d]. Returns [L,d]."""
        L = q_ids.shape[0]
        f = self.obs["field_in"](self.field_in(self.masked_mean(self.local_encode(q_ids, q_ngrams, q_mask), q_mask)))
        if patches.shape[0] == 0:  # engine skips field blocks without patches
            return self.obs["fn"](self.field_norm(f))
        f = f[:, None]
        kv = patches[None].expand(L, -1, -1)
        allowed = torch.ones(L, 1, patches.shape[0], dtype=torch.bool, device=f.device)
        for b in self.field:
            f = b(f, allowed, kv=kv)
        return self.obs["fn"](self.field_norm(f[:, 0]))

    def encode_candidates(self, c_ids, c_ngrams, c_mask):
        return self.obs["ci"](self.cand_in(self.masked_mean(self.local_encode(c_ids, c_ngrams, c_mask), c_mask)))

    # -- heads (logits in nats; the engine uses LOGIT_RES units per nat) --------
    def _null(self, f, w, b):
        w = fake_quant(w, w.detach().abs().amax().clamp(min=1e-8) / 127) if self.qat else w
        return f @ w + b

    def null_logit(self, f):
        return self._null(f, self.null_w, self.null_b)

    def null_choice_logit(self, f):
        return self._null(f, self.null_c_w, self.null_c_b)

    def span_scores(self, f, bytes_):
        """Returns (start [L,T], end [L,T])."""
        sq = self.obs["se"](self.start_q(f))
        eq = self.obs["se"](self.end_q(f))
        return sq @ bytes_.T, eq @ bytes_.T

    def choice_scores(self, f, cands, bytes_):
        """f [L,d]; cands [L,C,d]; bytes_ [T,dl] -> [L,C].

        score_k = <choice_q(f), cand_k> + max_i <ground_c(cand_k) + ground_f(f), byte_i>
        (the grounding term is 0 for an empty document)."""
        # 1/sqrt(dim) keeps logits O(1) (as in attention); in the integer
        # engine the factor folds into the requantization multiplier.
        sem = torch.einsum("ld,lcd->lc", self.obs["cq"](self.choice_q(f)), cands) / math.sqrt(self.c.d_model)
        if bytes_.shape[0] == 0:
            return sem
        q = self.obs["g"](self.obs["gc"](self.ground_c(cands)) + self.obs["gf"](self.ground_f(f))[:, None, :])
        return sem + (q @ bytes_.T).amax(-1) / math.sqrt(self.c.d_local)
