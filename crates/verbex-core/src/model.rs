//! Integer-only byte-level pointer extractor (DESIGN.md §4–§5).
//!
//! No floating point is allowed in this module (clippy-enforced). All rounding
//! and tie-breaking rules are fixed, so a given (model, schema, text) yields the
//! same bytes on every platform, thread count and SIMD level.
//!
//! Activations are flat row-major `Vec<i8>` buffers (`rows * width`).
#![deny(clippy::float_arithmetic)]

use crate::error::{Error, Result};
use crate::hash::ngram_bucket;
use crate::par;
use crate::patch::{patch_index_of_bytes, patch_starts};
use crate::predict::Prediction;
use crate::qmath::*;
use crate::schema::{FieldPlan, LeafKind};
use crate::store::{DType, TensorStore};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Config {
    /// Global (patch / field) width.
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    /// Local (byte-level) encoder width; small, as in BLT.
    pub d_local: usize,
    pub n_heads_local: usize,
    pub d_ff_local: usize,
    pub n_local: usize,
    pub n_global: usize,
    pub n_field: usize,
    /// Local attention half-window in bytes.
    pub window: usize,
    pub p_max: usize,
    pub ngram_min: usize,
    pub ngram_max: usize,
    pub buckets: u32,
    pub max_span: usize,
    pub max_doc_bytes: usize,
    pub max_query_bytes: usize,
}

impl Config {
    /// v0 target configuration (DESIGN.md §4.3).
    pub fn base() -> Self {
        Config {
            d_model: 512, n_heads: 8, d_ff: 2048,
            d_local: 128, n_heads_local: 4, d_ff_local: 512,
            n_local: 2, n_global: 12, n_field: 4,
            window: 64, p_max: 8, ngram_min: 3, ngram_max: 5, buckets: 65_536,
            max_span: 256, max_doc_bytes: 8_192, max_query_bytes: 512,
        }
    }

    /// Tiny configuration for tests and demos.
    pub fn tiny() -> Self {
        Config {
            d_model: 32, n_heads: 4, d_ff: 64,
            d_local: 16, n_heads_local: 2, d_ff_local: 32,
            n_local: 1, n_global: 2, n_field: 1,
            window: 8, p_max: 8, ngram_min: 3, ngram_max: 4, buckets: 257,
            max_span: 64, max_doc_bytes: 65_536, max_query_bytes: 256,
        }
    }

    fn n_ngrams(&self) -> usize {
        self.ngram_max + 1 - self.ngram_min
    }

    fn validate(&self) -> Result<()> {
        let ok = self.d_model > 0
            && self.n_heads > 0
            && self.d_model % self.n_heads == 0
            && self.d_local > 0
            && self.n_heads_local > 0
            && self.d_local % self.n_heads_local == 0
            && self.d_model <= 8192
            && self.d_ff <= 32768
            && self.d_ff_local <= 32768
            && self.ngram_min >= 1
            && self.ngram_max >= self.ngram_min
            && self.buckets > 0
            && self.p_max > 0
            && self.max_span > 0
            && self.max_doc_bytes > 0;
        if ok { Ok(()) } else { Err(Error::Model("invalid config".into())) }
    }
}

/// Margin index per leaf kind (`margins` tensor).
pub fn margin_index(kind: &LeafKind) -> usize {
    match kind {
        LeafKind::String => 0,
        LeafKind::Number => 1,
        LeafKind::Integer => 2,
        LeafKind::Date => 3,
        LeafKind::Boolean => 4,
        LeafKind::Enum(_) => 5,
    }
}

// ---------------------------------------------------------------------------
// Parameter specification: the single source of truth for tensor names/shapes.
// `verbex spec` dumps it so the Python exporter can validate against it.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct ParamSpec {
    pub tensors: Vec<TensorSpec>,
    pub scalars: Vec<String>,
}

impl ParamSpec {
    fn t(&mut self, name: String, dtype: DType, shape: &[usize]) {
        self.tensors.push(TensorSpec { name, dtype, shape: shape.to_vec() });
    }
    fn linear(&mut self, p: &str, n_in: usize, n_out: usize) {
        self.t(format!("{p}.w"), DType::I8, &[n_out, n_in]);
        self.t(format!("{p}.bias"), DType::I32, &[n_out]);
        self.t(format!("{p}.mult"), DType::I32, &[n_out]);
        self.t(format!("{p}.shift"), DType::U8, &[n_out]);
    }
    fn norm(&mut self, p: &str, d: usize) {
        self.t(format!("{p}.g"), DType::I32, &[d]);
        self.scalars.push(format!("{p}.shift"));
    }
    fn add(&mut self, p: &str) {
        for s in ["ma", "sa", "mb", "sb"] {
            self.scalars.push(format!("{p}.{s}"));
        }
    }
    fn block(&mut self, p: &str, d: usize, d_ff: usize) {
        self.norm(&format!("{p}.norm1"), d);
        for n in ["wq", "wk", "wv", "wo"] {
            self.linear(&format!("{p}.{n}"), d, d);
        }
        for s in ["score_mult", "score_shift", "out_mult", "out_shift"] {
            self.scalars.push(format!("{p}.attn.{s}"));
        }
        self.add(&format!("{p}.add1"));
        self.norm(&format!("{p}.norm2"), d);
        self.linear(&format!("{p}.ff1"), d, d_ff);
        self.t(format!("{p}.gelu"), DType::I8, &[256]);
        self.linear(&format!("{p}.ff2"), d_ff, d);
        self.add(&format!("{p}.add2"));
    }
}

pub fn param_spec(c: &Config) -> ParamSpec {
    let (d, dl) = (c.d_model, c.d_local);
    let mut s = ParamSpec::default();
    s.t("emb.byte".into(), DType::I8, &[256, dl]);
    s.t("emb.hash".into(), DType::I8, &[c.n_ngrams(), c.buckets as usize, dl]);
    s.scalars.extend(["emb.mult".to_string(), "emb.shift".to_string()]);
    for i in 0..c.n_local {
        s.block(&format!("local.{i}"), dl, c.d_ff_local);
    }
    s.linear("patch_in", dl, d);
    for i in 0..c.n_global {
        s.block(&format!("global.{i}"), d, c.d_ff);
    }
    s.norm("global_norm", d);
    s.linear("refine", d, dl);
    s.add("refine_add");
    s.norm("byte_norm", dl);
    s.linear("field_in", dl, d);
    for i in 0..c.n_field {
        s.block(&format!("field.{i}"), d, c.d_ff);
    }
    s.norm("field_norm", d);
    s.linear("start_q", d, dl);
    s.linear("end_q", d, dl);
    s.linear("choice_q", d, d);
    s.linear("cand_in", dl, d);
    s.linear("ground_c", d, dl);
    s.linear("ground_f", d, dl);
    s.add("ground_add");
    s.t("null.w".into(), DType::I8, &[d]);
    s.t("null_c.w".into(), DType::I8, &[d]);
    s.scalars.extend(
        [
            "null.bias", "null.mult", "null.shift", "null_c.bias", "null_c.mult", "null_c.shift",
            "span.mult", "span.shift", "choice.mult", "choice.shift", "ground.mult", "ground.shift",
        ]
        .map(String::from),
    );
    s.t("margins".into(), DType::I32, &[6]);
    s.t("exp_lut".into(), DType::U32, &[256]);
    s
}

// ---------------------------------------------------------------------------
// Loaded parameters
// ---------------------------------------------------------------------------

struct Norm {
    g: Vec<i32>,
    shift: u8,
}

impl Norm {
    fn rows(&self, x: &[i8]) -> Vec<i8> {
        let d = self.g.len();
        let mut out = vec![0i8; x.len()];
        for (xr, or) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            rmsnorm(xr, &self.g, self.shift, or);
        }
        out
    }
}

#[derive(Clone, Copy)]
struct AddQ {
    ma: i32,
    sa: u8,
    mb: i32,
    sb: u8,
}

impl AddQ {
    fn apply(&self, a: &mut [i8], b: &[i8]) {
        for (x, &y) in a.iter_mut().zip(b) {
            *x = add_requant(*x, self.ma, self.sa, y, self.mb, self.sb);
        }
    }
}

struct Block {
    d: usize,
    n_heads: usize,
    norm1: Norm,
    wq: QLinear,
    wk: QLinear,
    wv: QLinear,
    wo: QLinear,
    score_mult: i32,
    score_shift: u8,
    out_mult: i32,
    out_shift: u8,
    add1: AddQ,
    norm2: Norm,
    ff1: QLinear,
    gelu: Box<[i8; 256]>,
    ff2: QLinear,
    add2: AddQ,
}

/// `logit = requant_wide(<w, f> + bias, mult, shift)`.
struct NullHead {
    w: Vec<i8>,
    bias: i64,
    mult: i32,
    shift: u8,
}

impl NullHead {
    fn load(s: &TensorStore, p: &str, d: usize) -> Result<Self> {
        Ok(NullHead {
            w: s.i8s(&format!("{p}.w"), &[d])?,
            bias: s.scalar(&format!("{p}.bias"))?,
            mult: sc_i32(s, &format!("{p}.mult"))?,
            shift: sc_u8(s, &format!("{p}.shift"))?,
        })
    }
    fn logit(&self, f: &[i8]) -> i64 {
        requant_wide(dot_i8(&self.w, f) as i64 + self.bias, self.mult, self.shift)
    }
}

/// Precomputed keys/values (flat `rows * d`).
struct Kv {
    k: Vec<i8>,
    v: Vec<i8>,
}

pub struct Model {
    pub config: Config,
    fingerprint: [u8; 32],
    emb_byte: Vec<i8>,
    emb_hash: Vec<i8>,
    emb_mult: i32,
    emb_shift: u8,
    local: Vec<Block>,
    patch_in: QLinear,
    global: Vec<Block>,
    global_norm: Norm,
    refine: QLinear,
    refine_add: AddQ,
    byte_norm: Norm,
    field_in: QLinear,
    field: Vec<Block>,
    field_norm: Norm,
    start_q: QLinear,
    end_q: QLinear,
    choice_q: QLinear,
    cand_in: QLinear,
    ground_c: QLinear,
    ground_f: QLinear,
    ground_add: AddQ,
    ground_mult: i32,
    ground_shift: u8,
    null: NullHead,
    null_c: NullHead,
    span_mult: i32,
    span_shift: u8,
    choice_mult: i32,
    choice_shift: u8,
    margins: [i64; 6],
    exp_lut: Box<[u32; 256]>,
}

fn sc_i32(s: &TensorStore, n: &str) -> Result<i32> {
    i32::try_from(s.scalar(n)?).map_err(|_| Error::Model(format!("scalar {n} out of i32 range")))
}
fn sc_u8(s: &TensorStore, n: &str) -> Result<u8> {
    let v = s.scalar(n)?;
    if (0..=62).contains(&v) { Ok(v as u8) } else { Err(Error::Model(format!("shift {n} out of range"))) }
}

fn load_linear(s: &TensorStore, p: &str, n_in: usize, n_out: usize) -> Result<QLinear> {
    let shift = s.u8s(&format!("{p}.shift"), &[n_out])?;
    if shift.iter().any(|&v| v > 62) {
        return Err(Error::Model(format!("{p}.shift out of range")));
    }
    Ok(QLinear {
        n_in,
        n_out,
        w: s.i8s(&format!("{p}.w"), &[n_out, n_in])?,
        bias: s.i32s(&format!("{p}.bias"), &[n_out])?,
        mult: s.i32s(&format!("{p}.mult"), &[n_out])?,
        shift,
    })
}
fn load_norm(s: &TensorStore, p: &str, d: usize) -> Result<Norm> {
    Ok(Norm { g: s.i32s(&format!("{p}.g"), &[d])?, shift: sc_u8(s, &format!("{p}.shift"))? })
}
fn load_add(s: &TensorStore, p: &str) -> Result<AddQ> {
    Ok(AddQ {
        ma: sc_i32(s, &format!("{p}.ma"))?,
        sa: sc_u8(s, &format!("{p}.sa"))?,
        mb: sc_i32(s, &format!("{p}.mb"))?,
        sb: sc_u8(s, &format!("{p}.sb"))?,
    })
}
fn load_block(s: &TensorStore, p: &str, d: usize, n_heads: usize, d_ff: usize) -> Result<Block> {
    let gelu: [i8; 256] = s.i8s(&format!("{p}.gelu"), &[256])?.try_into().unwrap();
    Ok(Block {
        d,
        n_heads,
        norm1: load_norm(s, &format!("{p}.norm1"), d)?,
        wq: load_linear(s, &format!("{p}.wq"), d, d)?,
        wk: load_linear(s, &format!("{p}.wk"), d, d)?,
        wv: load_linear(s, &format!("{p}.wv"), d, d)?,
        wo: load_linear(s, &format!("{p}.wo"), d, d)?,
        score_mult: sc_i32(s, &format!("{p}.attn.score_mult"))?,
        score_shift: sc_u8(s, &format!("{p}.attn.score_shift"))?,
        out_mult: sc_i32(s, &format!("{p}.attn.out_mult"))?,
        out_shift: sc_u8(s, &format!("{p}.attn.out_shift"))?,
        add1: load_add(s, &format!("{p}.add1"))?,
        norm2: load_norm(s, &format!("{p}.norm2"), d)?,
        ff1: load_linear(s, &format!("{p}.ff1"), d, d_ff)?,
        gelu: Box::new(gelu),
        ff2: load_linear(s, &format!("{p}.ff2"), d_ff, d)?,
        add2: load_add(s, &format!("{p}.add2"))?,
    })
}

/// Encoded document, computed once per `extract` call.
pub struct DocState {
    n_bytes: usize,
    /// Refined, normalized byte states, `n_bytes * d_local` (span-head keys).
    bytes: Vec<i8>,
    /// Normalized patch states, `n_patches * d_model`.
    patches: Vec<i8>,
    n_patches: usize,
    /// Cross-attention keys/values over the patches, one per field block.
    /// Field-independent, so computed once per document.
    field_kv: Vec<Kv>,
    /// Byte `i` may start a span: it does not continue a run of ASCII letters
    /// or of ASCII digits begun at `i - 1` (see `word_edges`).
    can_start: Vec<bool>,
    /// Byte `i` may end a span (inclusive): the run does not continue at `i + 1`.
    can_end: Vec<bool>,
}

/// Span edges allowed by the word-edge rule: a span may not cut through a run
/// of ASCII letters or a run of ASCII digits ("Yas|kawa", "97|07"). A switch
/// between letters and digits ("25|mg") and any non-ASCII byte are edges, so
/// scripts written without spaces are unaffected.
pub fn word_edges(text: &[u8]) -> (Vec<bool>, Vec<bool>) {
    let class = |b: u8| if b.is_ascii_alphabetic() { 1 } else if b.is_ascii_digit() { 2 } else { 0 };
    let joined = |i: usize| class(text[i]) != 0 && class(text[i]) == class(text[i + 1]);
    let n = text.len();
    let can_start = (0..n).map(|i| i == 0 || !joined(i - 1)).collect();
    let can_end = (0..n).map(|i| i + 1 == n || !joined(i)).collect();
    (can_start, can_end)
}

fn pool_mean(x: &[i8], d: usize) -> Vec<i8> {
    let n = (x.len() / d).max(1) as i64;
    let mut sums = vec![0i64; d];
    for r in x.chunks_exact(d) {
        for (s, &v) in sums.iter_mut().zip(r) {
            *s += v as i64;
        }
    }
    sums.into_iter().map(|s| clamp_i8(round_div(s, n))).collect()
}

impl Model {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let store = TensorStore::from_bytes(bytes)?;
        let fingerprint: [u8; 32] = Sha256::digest(bytes).into();
        Self::from_store(&store, fingerprint)
    }

    pub fn from_store(s: &TensorStore, fingerprint: [u8; 32]) -> Result<Self> {
        let c: Config = serde_json::from_value(s.config.clone()).map_err(|e| Error::Model(format!("bad config: {e}")))?;
        c.validate()?;
        let (d, dl) = (c.d_model, c.d_local);
        let margins_v = s.i32s("margins", &[6])?;
        let mut margins = [0i64; 6];
        for (m, v) in margins.iter_mut().zip(margins_v) {
            *m = v as i64;
        }
        let exp_lut: [u32; 256] = s.u32s("exp_lut", &[256])?.try_into().unwrap();
        let blocks = |prefix: &str, n: usize, d: usize, h: usize, ff: usize| -> Result<Vec<Block>> {
            (0..n).map(|i| load_block(s, &format!("{prefix}.{i}"), d, h, ff)).collect()
        };
        Ok(Model {
            fingerprint,
            emb_byte: s.i8s("emb.byte", &[256, dl])?,
            emb_hash: s.i8s("emb.hash", &[c.n_ngrams(), c.buckets as usize, dl])?,
            emb_mult: sc_i32(s, "emb.mult")?,
            emb_shift: sc_u8(s, "emb.shift")?,
            local: blocks("local", c.n_local, dl, c.n_heads_local, c.d_ff_local)?,
            patch_in: load_linear(s, "patch_in", dl, d)?,
            global: blocks("global", c.n_global, d, c.n_heads, c.d_ff)?,
            global_norm: load_norm(s, "global_norm", d)?,
            refine: load_linear(s, "refine", d, dl)?,
            refine_add: load_add(s, "refine_add")?,
            byte_norm: load_norm(s, "byte_norm", dl)?,
            field_in: load_linear(s, "field_in", dl, d)?,
            field: blocks("field", c.n_field, d, c.n_heads, c.d_ff)?,
            field_norm: load_norm(s, "field_norm", d)?,
            start_q: load_linear(s, "start_q", d, dl)?,
            end_q: load_linear(s, "end_q", d, dl)?,
            choice_q: load_linear(s, "choice_q", d, d)?,
            cand_in: load_linear(s, "cand_in", dl, d)?,
            ground_c: load_linear(s, "ground_c", d, dl)?,
            ground_f: load_linear(s, "ground_f", d, dl)?,
            ground_add: load_add(s, "ground_add")?,
            ground_mult: sc_i32(s, "ground.mult")?,
            ground_shift: sc_u8(s, "ground.shift")?,
            null: NullHead::load(s, "null", d)?,
            null_c: NullHead::load(s, "null_c", d)?,
            span_mult: sc_i32(s, "span.mult")?,
            span_shift: sc_u8(s, "span.shift")?,
            choice_mult: sc_i32(s, "choice.mult")?,
            choice_shift: sc_u8(s, "choice.shift")?,
            margins,
            exp_lut: Box::new(exp_lut),
            config: c,
        })
    }

    // -- building blocks ----------------------------------------------------

    fn embed(&self, bytes: &[u8]) -> Vec<i8> {
        let c = &self.config;
        let dl = c.d_local;
        let mut out = vec![0i8; bytes.len() * dl];
        par::for_rows(&mut out, dl, dl * 4, |first, chunk| {
            let mut acc = vec![0i32; dl];
            for (r, orow) in chunk.chunks_exact_mut(dl).enumerate() {
                let i = first + r;
                for (a, &w) in acc.iter_mut().zip(&self.emb_byte[bytes[i] as usize * dl..][..dl]) {
                    *a = w as i32;
                }
                for (k, n) in (c.ngram_min..=c.ngram_max).enumerate() {
                    if let Some(b) = ngram_bucket(bytes, i, n, c.buckets) {
                        let off = (k * c.buckets as usize + b as usize) * dl;
                        for (a, &w) in acc.iter_mut().zip(&self.emb_hash[off..off + dl]) {
                            *a += w as i32;
                        }
                    }
                }
                for (o, &a) in orow.iter_mut().zip(&acc) {
                    *o = requant(a as i64, self.emb_mult, self.emb_shift);
                }
            }
        });
        out
    }

    fn kv(b: &Block, src: &[i8]) -> Kv {
        Kv { k: b.wk.forward_rows(src), v: b.wv.forward_rows(src) }
    }

    /// Pre-norm transformer block on `x` (flat rows of width `b.d`).
    /// `kv = None`: self-attention, optionally windowed. `Some`: cross-attention
    /// onto precomputed keys/values.
    fn block(&self, b: &Block, x: &mut [i8], kv: Option<&Kv>, window: Option<usize>) {
        let (d, h) = (b.d, b.n_heads);
        let dh = d / h;
        let xn = b.norm1.rows(x);
        let q = b.wq.forward_rows(&xn);
        let own;
        let kv = match kv {
            Some(kv) => kv,
            None => {
                own = Self::kv(b, &xn);
                &own
            }
        };
        let n_kv = kv.k.len() / d;
        let span = window.map(|w| 2 * w + 1).unwrap_or(n_kv).min(n_kv.max(1));
        let mut attn = vec![0i8; x.len()];
        par::for_rows(&mut attn, d, span * d * 2, |first, chunk| {
            let mut logits: Vec<i64> = Vec::with_capacity(span);
            let mut probs: Vec<u32> = Vec::with_capacity(span);
            let mut acc = vec![0i32; dh];
            for (r, arow) in chunk.chunks_exact_mut(d).enumerate() {
                let i = first + r;
                let (lo, hi) = match window {
                    Some(w) if n_kv > 0 => (i.saturating_sub(w), (i + w + 1).min(n_kv)),
                    _ => (0, n_kv),
                };
                if lo >= hi {
                    continue;
                }
                let qi = &q[i * d..(i + 1) * d];
                for head in 0..h {
                    let hs = head * dh..(head + 1) * dh;
                    logits.clear();
                    for j in lo..hi {
                        let s = dot_i8(&qi[hs.clone()], &kv.k[j * d + hs.start..j * d + hs.end]) as i64;
                        logits.push(requant_wide(s, b.score_mult, b.score_shift));
                    }
                    probs.resize(logits.len(), 0);
                    softmax(&logits, &self.exp_lut, &mut probs);
                    // sum_j p_j <= 2^15 and |v| <= 127, so |acc| < 2^22: i32 is exact.
                    acc.iter_mut().for_each(|a| *a = 0);
                    for (t, j) in (lo..hi).enumerate() {
                        let p = probs[t] as i32;
                        let vrow = &kv.v[j * d + hs.start..j * d + hs.end];
                        for (a, &v) in acc.iter_mut().zip(vrow) {
                            *a += p * v as i32;
                        }
                    }
                    for (o, &a) in arow[hs].iter_mut().zip(&acc) {
                        *o = requant(a as i64, b.out_mult, b.out_shift);
                    }
                }
            }
        });
        let o = b.wo.forward_rows(&attn);
        b.add1.apply(x, &o);
        let hn = b.norm2.rows(x);
        let mut ff = b.ff1.forward_rows(&hn);
        for z in ff.iter_mut() {
            *z = lut_i8(*z, &b.gelu);
        }
        let f2 = b.ff2.forward_rows(&ff);
        b.add2.apply(x, &f2);
    }

    fn local_encode(&self, bytes: &[u8]) -> Vec<i8> {
        let mut x = self.embed(bytes);
        for b in &self.local {
            self.block(b, &mut x, None, Some(self.config.window));
        }
        x
    }

    pub fn encode_doc(&self, text: &[u8]) -> Result<DocState> {
        let c = &self.config;
        if text.len() > c.max_doc_bytes {
            return Err(Error::Input(format!(
                "document is {} bytes; this model accepts at most {} per window",
                text.len(),
                c.max_doc_bytes
            )));
        }
        if text.is_empty() {
            return Ok(DocState { n_bytes: 0, bytes: vec![], patches: vec![], n_patches: 0, field_kv: vec![], can_start: vec![], can_end: vec![] });
        }
        let (d, dl) = (c.d_model, c.d_local);
        let x = self.local_encode(text);
        let starts = patch_starts(text, c.p_max);
        let mut pooled = Vec::with_capacity(starts.len() * dl);
        for (k, &s) in starts.iter().enumerate() {
            let e = starts.get(k + 1).copied().unwrap_or(text.len());
            pooled.extend(pool_mean(&x[s * dl..e * dl], dl));
        }
        let mut patches = self.patch_in.forward_rows(&pooled);
        for b in &self.global {
            self.block(b, &mut patches, None, None);
        }
        let patches = self.global_norm.rows(&patches);
        let back = self.refine.forward_rows(&patches);
        let pidx = patch_index_of_bytes(&starts, text.len());
        let mut r = x;
        for (i, row) in r.chunks_exact_mut(dl).enumerate() {
            let p = pidx[i] as usize;
            self.refine_add.apply(row, &back[p * dl..(p + 1) * dl]);
        }
        let bytes = self.byte_norm.rows(&r);
        let field_kv = self.field.iter().map(|b| Self::kv(b, &patches)).collect();
        debug_assert_eq!(patches.len(), starts.len() * d);
        let (can_start, can_end) = word_edges(text);
        Ok(DocState { n_bytes: text.len(), bytes, n_patches: starts.len(), patches, field_kv, can_start, can_end })
    }

    fn encode_text_pooled(&self, text: &[u8]) -> Vec<i8> {
        let t = &text[..text.len().min(self.config.max_query_bytes)];
        pool_mean(&self.local_encode(t), self.config.d_local)
    }

    fn encode_field(&self, query: &[u8], doc: &DocState) -> Vec<i8> {
        let mut f = self.field_in.forward_vec(&self.encode_text_pooled(query));
        if doc.n_patches > 0 {
            for (b, kv) in self.field.iter().zip(&doc.field_kv) {
                self.block(b, &mut f, Some(kv), None);
            }
        }
        self.field_norm.rows(&f)
    }

    fn null_logit(&self, f: &[i8]) -> i64 {
        self.null.logit(f)
    }

    /// Grounding term for one candidate: max over document bytes of
    /// `<ground_c(cand) + ground_f(f), byte_i>`, in logit units (0 if no bytes).
    fn ground_logit(&self, gc: &[i8], gf: &[i8], doc: &DocState) -> i64 {
        if doc.n_bytes == 0 {
            return 0;
        }
        let mut q = gc.to_vec();
        self.ground_add.apply(&mut q, gf);
        let mut acc = vec![0i32; doc.n_bytes];
        par::matmul(&doc.bytes, self.config.d_local, &q, &mut acc);
        let best = acc.iter().copied().max().unwrap_or(0) as i64;
        requant_wide(best, self.ground_mult, self.ground_shift)
    }

    /// Start and end scores for every byte: `(start, end)`, each `n_bytes` long.
    fn span_scores(&self, f: &[i8], doc: &DocState) -> (Vec<i64>, Vec<i64>) {
        let mut qe = self.start_q.forward_vec(f);
        qe.extend(self.end_q.forward_vec(f));
        let n = doc.n_bytes;
        let mut acc = vec![0i32; 2 * n];
        // Rows of `doc.bytes` act as the "weights": out[r][i] = <q_r, byte_i>.
        par::matmul(&doc.bytes, self.config.d_local, &qe, &mut acc);
        let start = acc[..n].iter().map(|&v| v as i64).collect();
        let end = acc[n..].iter().map(|&v| v as i64).collect();
        (start, end)
    }

    /// Best span by `start_s + end_e`, `s <= e < s + max_span`, edges per `word_edges`.
    /// Ties: smallest `e`, then smallest `s`. Returns `[s, e)` and its logit.
    fn best_span(&self, f: &[i8], doc: &DocState) -> Option<(usize, usize, i64)> {
        if doc.n_bytes == 0 {
            return None;
        }
        let (start, end) = self.span_scores(f, doc);
        let l = self.config.max_span;
        let mut dq: std::collections::VecDeque<usize> = Default::default();
        let mut best: Option<(usize, usize, i64)> = None;
        for e in 0..doc.n_bytes {
            // Monotonic deque of start candidates in [e-l+1, e]; keeps the
            // earliest index among equal scores.
            if doc.can_start[e] {
                while dq.back().is_some_and(|&j| start[j] < start[e]) {
                    dq.pop_back();
                }
                dq.push_back(e);
            }
            while dq.front().is_some_and(|&j| j + l <= e) {
                dq.pop_front();
            }
            let Some(&s) = dq.front() else { continue };
            if !doc.can_end[e] {
                continue;
            }
            let score = start[s] + end[e];
            if best.is_none_or(|(_, _, b)| score > b) {
                best = Some((s, e + 1, score));
            }
        }
        best.map(|(s, e, score)| (s, e, requant_wide(score, self.span_mult, self.span_shift)))
    }

    /// Debug trace of integer activations at each stage, for float-vs-integer
    /// comparison during export validation. Not part of the stable API.
    pub fn trace(&self, text: &[u8], query: &[u8]) -> serde_json::Value {
        let (d, dl) = (self.config.d_model, self.config.d_local);
        let rows = |v: &[i8], w: usize| -> Vec<Vec<i8>> { v.chunks(w).map(|c| c.to_vec()).collect() };
        let doc = self.encode_doc(text).expect("trace input within limits");
        let pooled = self.encode_text_pooled(query);
        let f = self.encode_field(query, &doc);
        let (start, end) = self.span_scores(&f, &doc);
        serde_json::json!({
            "emb": rows(&self.embed(text), dl), "local": rows(&self.local_encode(text), dl),
            "patches": rows(&doc.patches, d), "bytes": rows(&doc.bytes, dl),
            "q_pooled": pooled, "field": f, "start": start, "end": end,
            "null_logit": self.null_logit(&f),
        })
    }

    /// Per-leaf decision with the raw logits behind it (for calibration).
    pub fn decide_with_doc(&self, plan: &FieldPlan, doc: &DocState) -> Vec<LeafDecision> {
        // Encode each distinct choice candidate once.
        let mut texts: Vec<String> = Vec::new();
        for leaf in &plan.leaves {
            for (_, t) in leaf.kind.candidates() {
                if !texts.contains(&t) {
                    texts.push(t);
                }
            }
        }
        // (candidate vector, its grounding projection), per distinct candidate text.
        let cand_vecs: Vec<(Vec<i8>, Vec<i8>)> = par::map(texts.len(), 1 << 20, |i| {
            let cv = self.cand_in.forward_vec(&self.encode_text_pooled(texts[i].as_bytes()));
            let gc = self.ground_c.forward_vec(&cv);
            (cv, gc)
        });
        let cands: HashMap<&str, &(Vec<i8>, Vec<i8>)> = texts.iter().map(String::as_str).zip(&cand_vecs).collect();

        par::map(plan.leaves.len(), 1 << 20, |li| {
            let leaf = &plan.leaves[li];
            let f = self.encode_field(leaf.query.as_bytes(), doc);
            let margin = self.margins[margin_index(&leaf.kind)];
            if leaf.kind.is_choice() {
                // Choices: own null head; score = semantic match + grounding in the text.
                let null = self.null_c.logit(&f);
                let cq = self.choice_q.forward_vec(&f);
                let gf = self.ground_f.forward_vec(&f);
                let mut best: Option<(usize, i64)> = None;
                for (k, (_, text)) in leaf.kind.candidates().iter().enumerate() {
                    let (cv, gc) = cands[text.as_str()];
                    let score = requant_wide(dot_i8(&cq, cv) as i64, self.choice_mult, self.choice_shift)
                        + self.ground_logit(gc, &gf, doc);
                    if best.is_none_or(|(_, b)| score > b) {
                        best = Some((k, score));
                    }
                }
                LeafDecision::from(best.map(|(k, s)| (Prediction::Choice(k), s)), null, margin)
            } else {
                let null = self.null_logit(&f);
                let best = self.best_span(&f, doc).map(|(s, e, score)| (Prediction::Span { start: s, end: e }, score));
                LeafDecision::from(best, null, margin)
            }
        })
    }

    pub fn predict_with_doc(&self, plan: &FieldPlan, doc: &DocState) -> Vec<Prediction> {
        self.decide_with_doc(plan, doc).into_iter().map(|d| d.prediction).collect()
    }
}

/// Decision for one leaf plus the integer logits it was based on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LeafDecision {
    #[serde(skip)]
    pub prediction: Prediction,
    /// The best non-null candidate, even if abstained.
    #[serde(skip)]
    pub candidate: Option<Prediction>,
    pub best_logit: Option<i64>,
    pub null_logit: i64,
    pub margin: i64,
}

impl Default for LeafDecision {
    fn default() -> Self {
        LeafDecision { prediction: Prediction::Null, candidate: None, best_logit: None, null_logit: 0, margin: 0 }
    }
}

impl LeafDecision {
    /// Abstention rule (DESIGN.md §4.4): value only if `best > null + margin`.
    fn from(best: Option<(Prediction, i64)>, null: i64, margin: i64) -> Self {
        let (candidate, best_logit) = match best {
            Some((p, s)) => (Some(p), Some(s)),
            None => (None, None),
        };
        let prediction = match (&candidate, best_logit) {
            (Some(p), Some(s)) if s > null + margin => p.clone(),
            _ => Prediction::Null,
        };
        LeafDecision { prediction, candidate, best_logit, null_logit: null, margin }
    }
}

impl Model {
    /// SHA-256 of the model file.
    pub fn fingerprint_bytes(&self) -> [u8; 32] {
        self.fingerprint
    }
}

#[cfg(test)]
mod tests {
    use super::word_edges;

    #[test]
    fn word_edges_forbid_cuts_inside_runs() {
        let (s, e) = word_edges(b"Yaskawa 25mg 9707.99");
        let starts: Vec<usize> = (0..s.len()).filter(|&i| s[i]).collect();
        let ends: Vec<usize> = (0..e.len()).filter(|&i| e[i]).collect();
        // "Yaskawa" only at 0..=6; "25" / "mg" split at the digit-letter switch.
        assert_eq!(starts, vec![0, 7, 8, 10, 12, 13, 17, 18]);
        assert_eq!(ends, vec![6, 7, 9, 11, 12, 16, 17, 19]);
        // Non-ASCII bytes are always edges.
        let (s, e) = word_edges("日本".as_bytes());
        assert!(s.iter().all(|&b| b) && e.iter().all(|&b| b));
    }
}
