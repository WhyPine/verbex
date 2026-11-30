//! Integer-only byte-level pointer extractor (DESIGN.md §4–§5).
//!
//! No floating point is allowed in this module (clippy-enforced). All rounding
//! and tie-breaking rules are fixed, so a given (model, schema, text) yields the
//! same bytes on every platform.
#![deny(clippy::float_arithmetic)]

use crate::error::{Error, Result};
use crate::hash::ngram_bucket;
use crate::patch::{patch_index_of_bytes, patch_starts};
use crate::predict::{Prediction, Predictor};
use crate::qmath::*;
use crate::schema::{FieldPlan, LeafKind};
use crate::store::{DType, TensorStore};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Config {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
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
            d_model: 512, n_heads: 8, d_ff: 2048, n_local: 2, n_global: 12, n_field: 4,
            window: 64, p_max: 8, ngram_min: 3, ngram_max: 5, buckets: 65_536,
            max_span: 256, max_doc_bytes: 65_536, max_query_bytes: 512,
        }
    }

    /// Tiny configuration for tests and demos.
    pub fn tiny() -> Self {
        Config {
            d_model: 32, n_heads: 4, d_ff: 64, n_local: 1, n_global: 2, n_field: 1,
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
            && self.d_model <= 8192
            && self.d_ff <= 32768
            && self.ngram_min >= 1
            && self.ngram_max >= self.ngram_min
            && self.buckets > 0
            && self.p_max > 0
            && self.max_span > 0;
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
    fn block(&mut self, p: &str, c: &Config) {
        let d = c.d_model;
        self.norm(&format!("{p}.norm1"), d);
        for n in ["wq", "wk", "wv", "wo"] {
            self.linear(&format!("{p}.{n}"), d, d);
        }
        for s in ["score_mult", "score_shift", "out_mult", "out_shift"] {
            self.scalars.push(format!("{p}.attn.{s}"));
        }
        self.add(&format!("{p}.add1"));
        self.norm(&format!("{p}.norm2"), d);
        self.linear(&format!("{p}.ff1"), d, c.d_ff);
        self.t(format!("{p}.gelu"), DType::I8, &[256]);
        self.linear(&format!("{p}.ff2"), c.d_ff, d);
        self.add(&format!("{p}.add2"));
    }
}

pub fn param_spec(c: &Config) -> ParamSpec {
    let d = c.d_model;
    let mut s = ParamSpec::default();
    s.t("emb.byte".into(), DType::I8, &[256, d]);
    s.t("emb.hash".into(), DType::I8, &[c.n_ngrams(), c.buckets as usize, d]);
    s.scalars.extend(["emb.mult".to_string(), "emb.shift".to_string()]);
    for i in 0..c.n_local {
        s.block(&format!("local.{i}"), c);
    }
    s.linear("patch_in", d, d);
    for i in 0..c.n_global {
        s.block(&format!("global.{i}"), c);
    }
    s.norm("global_norm", d);
    s.linear("refine", d, d);
    s.add("refine_add");
    s.norm("byte_norm", d);
    s.linear("field_in", d, d);
    for i in 0..c.n_field {
        s.block(&format!("field.{i}"), c);
    }
    s.norm("field_norm", d);
    s.linear("start_q", d, d);
    s.linear("end_q", d, d);
    s.linear("choice_q", d, d);
    s.linear("cand_in", d, d);
    s.t("null.w".into(), DType::I8, &[d]);
    s.scalars.extend(
        ["null.bias", "null.mult", "null.shift", "span.mult", "span.shift", "choice.mult", "choice.shift"]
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
    fn apply(&self, x: &[i8]) -> Vec<i8> {
        let mut out = vec![0i8; x.len()];
        rmsnorm(x, &self.g, self.shift, &mut out);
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
    null_w: Vec<i8>,
    null_bias: i64,
    null_mult: i32,
    null_shift: u8,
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
fn load_block(s: &TensorStore, p: &str, c: &Config) -> Result<Block> {
    let d = c.d_model;
    let gelu: [i8; 256] = s.i8s(&format!("{p}.gelu"), &[256])?.try_into().unwrap();
    Ok(Block {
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
        ff1: load_linear(s, &format!("{p}.ff1"), d, c.d_ff)?,
        gelu: Box::new(gelu),
        ff2: load_linear(s, &format!("{p}.ff2"), c.d_ff, d)?,
        add2: load_add(s, &format!("{p}.add2"))?,
    })
}

/// Encoded document, computed once per `extract` call.
pub struct DocState {
    /// Refined, normalized byte states (span-head keys).
    bytes: Vec<Vec<i8>>,
    /// Normalized patch states (cross-attention keys/values for fields).
    patches: Vec<Vec<i8>>,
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
        let d = c.d_model;
        let margins_v = s.i32s("margins", &[6])?;
        let mut margins = [0i64; 6];
        for (m, v) in margins.iter_mut().zip(margins_v) {
            *m = v as i64;
        }
        let exp_lut: [u32; 256] = s.u32s("exp_lut", &[256])?.try_into().unwrap();
        Ok(Model {
            fingerprint,
            emb_byte: s.i8s("emb.byte", &[256, d])?,
            emb_hash: s.i8s("emb.hash", &[c.n_ngrams(), c.buckets as usize, d])?,
            emb_mult: sc_i32(s, "emb.mult")?,
            emb_shift: sc_u8(s, "emb.shift")?,
            local: (0..c.n_local).map(|i| load_block(s, &format!("local.{i}"), &c)).collect::<Result<_>>()?,
            patch_in: load_linear(s, "patch_in", d, d)?,
            global: (0..c.n_global).map(|i| load_block(s, &format!("global.{i}"), &c)).collect::<Result<_>>()?,
            global_norm: load_norm(s, "global_norm", d)?,
            refine: load_linear(s, "refine", d, d)?,
            refine_add: load_add(s, "refine_add")?,
            byte_norm: load_norm(s, "byte_norm", d)?,
            field_in: load_linear(s, "field_in", d, d)?,
            field: (0..c.n_field).map(|i| load_block(s, &format!("field.{i}"), &c)).collect::<Result<_>>()?,
            field_norm: load_norm(s, "field_norm", d)?,
            start_q: load_linear(s, "start_q", d, d)?,
            end_q: load_linear(s, "end_q", d, d)?,
            choice_q: load_linear(s, "choice_q", d, d)?,
            cand_in: load_linear(s, "cand_in", d, d)?,
            null_w: s.i8s("null.w", &[d])?,
            null_bias: s.scalar("null.bias")?,
            null_mult: sc_i32(s, "null.mult")?,
            null_shift: sc_u8(s, "null.shift")?,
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

    fn embed(&self, bytes: &[u8]) -> Vec<Vec<i8>> {
        let c = &self.config;
        let d = c.d_model;
        let mut out = Vec::with_capacity(bytes.len());
        let mut acc = vec![0i32; d];
        for i in 0..bytes.len() {
            let row = &self.emb_byte[bytes[i] as usize * d..][..d];
            for (a, &w) in acc.iter_mut().zip(row) {
                *a = w as i32;
            }
            for (k, n) in (c.ngram_min..=c.ngram_max).enumerate() {
                if let Some(b) = ngram_bucket(bytes, i, n, c.buckets) {
                    let off = (k * c.buckets as usize + b as usize) * d;
                    for (a, &w) in acc.iter_mut().zip(&self.emb_hash[off..off + d]) {
                        *a += w as i32;
                    }
                }
            }
            out.push(acc.iter().map(|&a| requant(a as i64, self.emb_mult, self.emb_shift)).collect());
        }
        out
    }

    /// Pre-norm transformer block. `kv = None` is self-attention (optionally
    /// windowed); `Some(kv)` is cross-attention onto already-normalized rows.
    fn block(&self, b: &Block, x: &mut [Vec<i8>], kv: Option<&[Vec<i8>]>, window: Option<usize>) {
        let c = &self.config;
        let (d, h) = (c.d_model, c.n_heads);
        let dh = d / h;
        let xn: Vec<Vec<i8>> = x.iter().map(|r| b.norm1.apply(r)).collect();
        let src: &[Vec<i8>] = kv.unwrap_or(&xn);
        let q: Vec<Vec<i8>> = xn.iter().map(|r| b.wq.forward_vec(r)).collect();
        let k: Vec<Vec<i8>> = src.iter().map(|r| b.wk.forward_vec(r)).collect();
        let v: Vec<Vec<i8>> = src.iter().map(|r| b.wv.forward_vec(r)).collect();
        let n_kv = src.len();

        let mut logits: Vec<i64> = Vec::new();
        let mut probs: Vec<u32> = Vec::new();
        let mut attn = vec![0i8; d];
        let mut tmp = vec![0i8; d];
        for i in 0..x.len() {
            let (lo, hi) = match (window, kv) {
                (Some(w), None) => (i.saturating_sub(w), (i + w + 1).min(n_kv)),
                _ => (0, n_kv),
            };
            if lo >= hi {
                continue;
            }
            for head in 0..h {
                let hs = head * dh..(head + 1) * dh;
                logits.clear();
                for j in lo..hi {
                    let s = dot_i8(&q[i][hs.clone()], &k[j][hs.clone()]) as i64;
                    logits.push(requant_wide(s, b.score_mult, b.score_shift));
                }
                probs.resize(logits.len(), 0);
                softmax(&logits, &self.exp_lut, &mut probs);
                for ch in hs.clone() {
                    let mut o: i64 = 0;
                    for (t, j) in (lo..hi).enumerate() {
                        o += probs[t] as i64 * v[j][ch] as i64;
                    }
                    attn[ch] = requant(o, b.out_mult, b.out_shift);
                }
            }
            b.wo.forward(&attn, &mut tmp);
            b.add1.apply(&mut x[i], &tmp);

            let hn = b.norm2.apply(&x[i]);
            let mut ff = b.ff1.forward_vec(&hn);
            for z in ff.iter_mut() {
                *z = lut_i8(*z, &b.gelu);
            }
            b.ff2.forward(&ff, &mut tmp);
            b.add2.apply(&mut x[i], &tmp);
        }
    }

    fn local_encode(&self, bytes: &[u8]) -> Vec<Vec<i8>> {
        let mut x = self.embed(bytes);
        for b in &self.local {
            self.block(b, &mut x, None, Some(self.config.window));
        }
        x
    }

    fn pool_mean(rows: &[Vec<i8>], d: usize) -> Vec<i8> {
        let n = rows.len().max(1) as i64;
        (0..d)
            .map(|c| clamp_i8(round_div(rows.iter().map(|r| r[c] as i64).sum(), n)))
            .collect()
    }

    pub fn encode_doc(&self, text: &[u8]) -> Result<DocState> {
        let c = &self.config;
        if text.len() > c.max_doc_bytes {
            return Err(Error::Input(format!(
                "document is {} bytes; this model accepts at most {}",
                text.len(),
                c.max_doc_bytes
            )));
        }
        if text.is_empty() {
            return Ok(DocState { bytes: vec![], patches: vec![] });
        }
        let d = c.d_model;
        let x = self.local_encode(text);
        let starts = patch_starts(text, c.p_max);
        let mut patches: Vec<Vec<i8>> = starts
            .iter()
            .enumerate()
            .map(|(k, &s)| {
                let e = starts.get(k + 1).copied().unwrap_or(text.len());
                self.patch_in.forward_vec(&Self::pool_mean(&x[s..e], d))
            })
            .collect();
        for b in &self.global {
            self.block(b, &mut patches, None, None);
        }
        let patches: Vec<Vec<i8>> = patches.iter().map(|p| self.global_norm.apply(p)).collect();
        let back: Vec<Vec<i8>> = patches.iter().map(|p| self.refine.forward_vec(p)).collect();
        let pidx = patch_index_of_bytes(&starts, text.len());
        let bytes = x
            .into_iter()
            .enumerate()
            .map(|(i, mut r)| {
                self.refine_add.apply(&mut r, &back[pidx[i] as usize]);
                self.byte_norm.apply(&r)
            })
            .collect();
        Ok(DocState { bytes, patches })
    }

    fn encode_text_pooled(&self, text: &[u8]) -> Vec<i8> {
        let t = &text[..text.len().min(self.config.max_query_bytes)];
        Self::pool_mean(&self.local_encode(t), self.config.d_model)
    }

    fn encode_field(&self, query: &[u8], doc: &DocState) -> Vec<i8> {
        let f = self.field_in.forward_vec(&self.encode_text_pooled(query));
        let mut fx = vec![f];
        if !doc.patches.is_empty() {
            for b in &self.field {
                self.block(b, &mut fx, Some(&doc.patches), None);
            }
        }
        self.field_norm.apply(&fx[0])
    }

    fn null_logit(&self, f: &[i8]) -> i64 {
        requant_wide(dot_i8(&self.null_w, f) as i64 + self.null_bias, self.null_mult, self.null_shift)
    }

    /// Best span by `start_s + end_e`, `s <= e < s + max_span`.
    /// Ties: smallest `e`, then smallest `s`.
    fn best_span(&self, f: &[i8], doc: &DocState) -> Option<(usize, usize, i64)> {
        let n = doc.bytes.len();
        if n == 0 {
            return None;
        }
        let sq = self.start_q.forward_vec(f);
        let eq = self.end_q.forward_vec(f);
        let start: Vec<i64> = doc.bytes.iter().map(|b| dot_i8(&sq, b) as i64).collect();
        let end: Vec<i64> = doc.bytes.iter().map(|b| dot_i8(&eq, b) as i64).collect();
        let l = self.config.max_span;
        let mut dq: std::collections::VecDeque<usize> = Default::default();
        let mut best: Option<(usize, usize, i64)> = None;
        for e in 0..n {
            // Monotonic deque of start candidates in [e-l+1, e]; keeps the
            // earliest index among equal scores.
            while dq.back().is_some_and(|&j| start[j] < start[e]) {
                dq.pop_back();
            }
            dq.push_back(e);
            while dq.front().is_some_and(|&j| j + l <= e) {
                dq.pop_front();
            }
            let s = *dq.front().unwrap();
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
        let emb = self.embed(text);
        let local = self.local_encode(text);
        let doc = self.encode_doc(text).expect("trace input within limits");
        let pooled = self.encode_text_pooled(query);
        let f_in = self.field_in.forward_vec(&pooled);
        let f = self.encode_field(query, &doc);
        let sq = self.start_q.forward_vec(&f);
        let start: Vec<i64> = doc.bytes.iter().map(|b| dot_i8(&sq, b) as i64).collect();
        serde_json::json!({
            "emb": emb, "local": local, "patches": doc.patches, "bytes": doc.bytes,
            "q_pooled": pooled, "field_in": f_in, "field": f, "start_q": sq, "start": start,
            "null_logit": self.null_logit(&f),
        })
    }

    pub fn predict_with_doc(&self, plan: &FieldPlan, doc: &DocState) -> Vec<Prediction> {
        let mut cand_cache: HashMap<String, Vec<i8>> = HashMap::new();
        plan.leaves
            .iter()
            .map(|leaf| {
                let f = self.encode_field(leaf.query.as_bytes(), doc);
                let null = self.null_logit(&f) + self.margins[margin_index(&leaf.kind)];
                if leaf.kind.is_choice() {
                    let cq = self.choice_q.forward_vec(&f);
                    let mut best: Option<(usize, i64)> = None;
                    for (k, (_, text)) in leaf.kind.candidates().iter().enumerate() {
                        let cv = cand_cache
                            .entry(text.clone())
                            .or_insert_with(|| self.cand_in.forward_vec(&self.encode_text_pooled(text.as_bytes())));
                        let score = requant_wide(dot_i8(&cq, cv) as i64, self.choice_mult, self.choice_shift);
                        if best.is_none_or(|(_, b)| score > b) {
                            best = Some((k, score));
                        }
                    }
                    match best {
                        Some((k, s)) if s > null => Prediction::Choice(k),
                        _ => Prediction::Null,
                    }
                } else {
                    match self.best_span(&f, doc) {
                        Some((s, e, score)) if score > null => Prediction::Span { start: s, end: e },
                        _ => Prediction::Null,
                    }
                }
            })
            .collect()
    }
}

impl Predictor for Model {
    fn predict(&self, text: &[u8], plan: &FieldPlan) -> Result<Vec<Prediction>> {
        let doc = self.encode_doc(text)?;
        Ok(self.predict_with_doc(plan, &doc))
    }

    fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
}
