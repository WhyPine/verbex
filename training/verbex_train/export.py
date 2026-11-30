"""Exports a trained `VerbexModel` to the integer `.vbx` format read by the Rust engine.

All floating-point work happens here, once: activation scales come from the
observers, and every requantization becomes an integer (multiplier, shift). The
engine never evaluates a float. The tensor names, shapes and dtypes are
validated against the engine's own `param_spec`, so a mismatch fails at export
time, not at inference time.
"""

from __future__ import annotations

import json
import math
import struct
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from .model import LOGIT_RES, Block, Observer, RMSNorm, VerbexModel

MAGIC = b"VBX\x01"
# Integer semantics this exporter targets; must equal the engine's
# store::SEMANTICS_VERSION (checked in validate_against_engine).
SEMANTICS_VERSION = 2
I32_MAX = 2**31 - 1


def to_fixed(m: float, target_bits: int = 15, max_shift: int = 62) -> tuple[int, int]:
    """Represents m >= 0 as mult / 2**shift with mult in [2**(t-1), 2**t) when possible."""
    if not math.isfinite(m) or m < 0:
        raise ValueError(f"bad multiplier {m}")
    if m == 0:
        return 0, 0
    shift = 0
    while m * 2**shift < 2 ** (target_bits - 1) and shift < max_shift:
        shift += 1
    return min(round(m * 2**shift), I32_MAX), shift


class Writer:
    def __init__(self, config: dict):
        self.config = config
        self.tensors: dict[str, tuple[str, list[int], bytes]] = {}
        self.scalars: dict[str, int] = {}

    def t(self, name: str, dtype: str, arr) -> None:
        np_dtype = {"i8": np.int8, "u8": np.uint8, "i32": np.int32, "u32": np.uint32}[dtype]
        a = np.asarray(arr)
        info = np.iinfo(np_dtype)
        if a.size and (a.min() < info.min or a.max() > info.max):
            raise OverflowError(f"{name}: values out of {dtype} range")
        a = a.astype(np_dtype)
        self.tensors[name] = (dtype, list(a.shape), a.astype(a.dtype.newbyteorder("<")).tobytes())

    def s(self, name: str, v: int) -> None:
        self.scalars[name] = int(v)

    def to_bytes(self, meta: dict | None = None) -> bytes:
        metas, blob = [], bytearray()
        for name in sorted(self.tensors):
            dtype, shape, data = self.tensors[name]
            metas.append({"name": name, "dtype": dtype, "shape": shape, "offset": len(blob)})
            blob += data
        header = json.dumps({"format": "verbex", "version": 1, "config": self.config, "scalars": self.scalars,
                             "tensors": metas,
                             "semantics": SEMANTICS_VERSION, "meta": meta or {}}).encode()
        return MAGIC + struct.pack("<I", len(header)) + header + bytes(blob)


def _s(o: Observer) -> float:
    if not bool(o.seen):
        raise RuntimeError("observer never saw data; run calibration batches before export")
    return float(o.scale)


class Exporter:
    def __init__(self, model: VerbexModel):
        self.m = model
        self.w = Writer(model.c.to_dict())

    def linear(self, name: str, lin, s_in: float, s_out: float) -> None:
        W = lin.weight.detach().double().cpu()
        sw = (W.abs().amax(dim=1).clamp(min=1e-12) / 127.0)
        wq = torch.clamp(torch.round(W / sw[:, None]), -127, 127).to(torch.int64)
        b = lin.bias.detach().double().cpu() if lin.bias is not None else torch.zeros(W.shape[0], dtype=torch.float64)
        bias = torch.round(b / (s_in * sw)).clamp(-I32_MAX, I32_MAX).to(torch.int64)
        mults, shifts = zip(*(to_fixed(s_in * float(sc) / s_out) for sc in sw))
        self.w.t(f"{name}.w", "i8", wq.numpy())
        self.w.t(f"{name}.bias", "i32", bias.numpy())
        self.w.t(f"{name}.mult", "i32", np.array(mults))
        self.w.t(f"{name}.shift", "u8", np.array(shifts))

    def norm(self, name: str, norm: RMSNorm, s_out: float) -> None:
        g = norm.g.detach().double().cpu() / s_out
        gmax = float(g.abs().max().clamp(min=1e-12))
        k = math.floor(math.log2(2**15 / gmax))
        shift = max(0, min(62, 22 + k))
        G = torch.round(g * 2.0 ** (shift - 22)).to(torch.int64)
        if G.abs().max() >= 2**20:
            raise OverflowError(f"{name}: norm multiplier too large")
        self.w.t(f"{name}.g", "i32", G.numpy())
        self.w.s(f"{name}.shift", shift)

    def add(self, name: str, s_a: float, s_b: float, s_out: float) -> None:
        ma, sa = to_fixed(s_a / s_out)
        mb, sb = to_fixed(s_b / s_out)
        for k, v in (("ma", ma), ("sa", sa), ("mb", mb), ("sb", sb)):
            self.w.s(f"{name}.{k}", v)

    def block(self, name: str, b: Block, s_x: float, s_kv: float | None) -> float:
        """Exports one block; returns the residual output scale."""
        dh = b.d // b.h
        o = {k: _s(v) for k, v in b.obs.items()}
        s_src = o["n1"] if s_kv is None else s_kv
        self.norm(f"{name}.norm1", b.norm1, o["n1"])
        self.linear(f"{name}.wq", b.wq, o["n1"], o["q"])
        self.linear(f"{name}.wk", b.wk, s_src, o["k"])
        self.linear(f"{name}.wv", b.wv, s_src, o["v"])
        self.linear(f"{name}.wo", b.wo, o["attn"], o["wo"])
        sm, ss = to_fixed(o["q"] * o["k"] * LOGIT_RES / math.sqrt(dh))
        om, os_ = to_fixed(o["v"] / (2**15 * o["attn"]))
        self.w.s(f"{name}.attn.score_mult", sm)
        self.w.s(f"{name}.attn.score_shift", ss)
        self.w.s(f"{name}.attn.out_mult", om)
        self.w.s(f"{name}.attn.out_shift", os_)
        self.add(f"{name}.add1", s_x, o["wo"], o["add1"])
        self.norm(f"{name}.norm2", b.norm2, o["n2"])
        self.linear(f"{name}.ff1", b.ff1, o["n2"], o["ff1"])
        xs = torch.arange(-128, 128, dtype=torch.float64) * o["ff1"]
        lut = torch.clamp(torch.round(F.gelu(xs) / o["gelu"]), -127, 127).to(torch.int64)
        self.w.t(f"{name}.gelu", "i8", lut.numpy())
        self.linear(f"{name}.ff2", b.ff2, o["gelu"], o["ff2"])
        self.add(f"{name}.add2", o["add1"], o["ff2"], o["add2"])
        return o["add2"]

    def run(self, margins: Iterable[int] = (0,) * 6) -> Writer:
        m, c, w = self.m, self.m.c, self.w
        ob = {k: _s(v) for k, v in m.obs.items()}

        # Embeddings: both tables share one scale; integer sum, then requantize.
        s_et = float(m.emb_scale())
        w.t("emb.byte", "i8", torch.clamp(torch.round(m.emb_byte.weight.detach().double().cpu() / s_et), -127, 127).to(torch.int64).numpy())
        wh = torch.clamp(torch.round(m.emb_hash.weight.detach().double().cpu() / s_et), -127, 127).to(torch.int64)
        w.t("emb.hash", "i8", wh.view(c.n_ngrams, c.buckets, c.d_local).numpy())
        em, es = to_fixed(s_et / ob["emb"])
        w.s("emb.mult", em)
        w.s("emb.shift", es)

        s = ob["emb"]
        for i, b in enumerate(m.local):
            s = self.block(f"local.{i}", b, s, None)
        s_local = s
        self.linear("patch_in", m.patch_in, s_local, ob["patch_in"])
        s = ob["patch_in"]
        for i, b in enumerate(m.glob):
            s = self.block(f"global.{i}", b, s, None)
        self.norm("global_norm", m.global_norm, ob["gn"])
        self.linear("refine", m.refine, ob["gn"], ob["refine"])
        self.add("refine_add", s_local, ob["refine"], ob["radd"])
        self.norm("byte_norm", m.byte_norm, ob["bn"])

        self.linear("field_in", m.field_in, s_local, ob["field_in"])
        s = ob["field_in"]
        for i, b in enumerate(m.field):
            s = self.block(f"field.{i}", b, s, ob["gn"])
        self.norm("field_norm", m.field_norm, ob["fn"])

        self.linear("start_q", m.start_q, ob["fn"], ob["se"])
        self.linear("end_q", m.end_q, ob["fn"], ob["se"])
        self.linear("choice_q", m.choice_q, ob["fn"], ob["cq"])
        self.linear("cand_in", m.cand_in, s_local, ob["ci"])

        for name, nw_p, nb_p in (("null", m.null_w, m.null_b), ("null_c", m.null_c_w, m.null_c_b)):
            nw = nw_p.detach().double().cpu()
            s_nw = float(nw.abs().max().clamp(min=1e-12)) / 127.0
            w.t(f"{name}.w", "i8", torch.clamp(torch.round(nw / s_nw), -127, 127).to(torch.int64).numpy())
            w.s(f"{name}.bias", round(float(nb_p) / (s_nw * ob["fn"])))
            nm, ns = to_fixed(s_nw * ob["fn"] * LOGIT_RES)
            w.s(f"{name}.mult", nm)
            w.s(f"{name}.shift", ns)
        sm, ss = to_fixed(ob["se"] * ob["bn"] * LOGIT_RES)
        w.s("span.mult", sm)
        w.s("span.shift", ss)
        # Choice logits carry the model's 1/sqrt(dim) scaling.
        cm, cs = to_fixed(ob["cq"] * ob["ci"] * LOGIT_RES / math.sqrt(c.d_model))
        w.s("choice.mult", cm)
        w.s("choice.shift", cs)
        self.linear("ground_c", m.ground_c, ob["ci"], ob["gc"])
        self.linear("ground_f", m.ground_f, ob["fn"], ob["gf"])
        self.add("ground_add", ob["gc"], ob["gf"], ob["g"])
        gm, gs = to_fixed(ob["g"] * ob["bn"] * LOGIT_RES / math.sqrt(c.d_local))
        w.s("ground.mult", gm)
        w.s("ground.shift", gs)
        w.t("margins", "i32", np.array(list(margins)))
        w.t("exp_lut", "u32", np.array([round(2**16 * math.exp(-k / LOGIT_RES)) for k in range(256)]))
        return w


def validate_against_engine(writer: Writer) -> None:
    """Checks names/dtypes/shapes against the Rust engine's param_spec (needs the `verbex` wheel)."""
    try:
        from verbex import _verbex  # type: ignore
    except ImportError:
        print("warning: verbex wheel not installed; skipping spec validation")
        return
    if _verbex.SEMANTICS_VERSION != SEMANTICS_VERSION:
        raise RuntimeError(
            f"installed verbex engine implements integer semantics v{_verbex.SEMANTICS_VERSION}, "
            f"this exporter targets v{SEMANTICS_VERSION}; rebuild the wheel (maturin develop) or update verbex-train"
        )
    spec = json.loads(_verbex.param_spec(json.dumps(writer.config)))["spec"]
    want = {t["name"]: (t["dtype"], t["shape"]) for t in spec["tensors"]}
    have = {n: (d, s) for n, (d, s, _) in writer.tensors.items()}
    if want != have:
        missing = sorted(set(want) - set(have))
        extra = sorted(set(have) - set(want))
        wrong = sorted(n for n in set(want) & set(have) if want[n] != have[n])
        raise ValueError(f"tensor spec mismatch: missing={missing[:5]} extra={extra[:5]} wrong={wrong[:5]}")
    if set(spec["scalars"]) != set(writer.scalars):
        raise ValueError(f"scalar spec mismatch: {sorted(set(spec['scalars']) ^ set(writer.scalars))[:5]}")


def export(model: VerbexModel, path: str, margins: Iterable[int] = (0,) * 6, meta: dict | None = None) -> bytes:
    model.eval()
    with torch.no_grad():
        writer = Exporter(model).run(margins)
    validate_against_engine(writer)
    data = writer.to_bytes(meta)
    with open(path, "wb") as f:
        f.write(data)
    return data
