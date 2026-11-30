//! Deterministic long-document windowing (DESIGN.md §10).
//!
//! Documents longer than `max_doc_bytes` are split into overlapping windows
//! whose boundaries are patch starts of the full document (so each window's
//! patches match the full-document patching). The overlap is `2 * max_span`, so
//! any span the model can emit lies wholly inside at least one window.
//!
//! Merge rules (all integer, ties to the earliest window):
//! * leaf outside any array: take the window where `best - (null + margin)` is
//!   largest; null if it is <= 0 in every window;
//! * array: concatenate present items window by window (document order), drop
//!   items whose predictions (absolute spans / choices) equal an earlier item,
//!   keep the first `max_items`.
//!
//! A document that fits in one window takes the single-window path unchanged.

use crate::error::{Error, Result};
use crate::model::{LeafDecision, Model};
use crate::patch::patch_starts;
use crate::predict::{Prediction, Predictor};
use crate::schema::{FieldPlan, Node};

/// Hard ceiling on total input size, to bound work for untrusted inputs.
pub const MAX_TOTAL_BYTES: usize = 64 << 20;

/// Window `[start, end)` byte ranges for a document of `text.len()` bytes.
pub fn windows(text: &[u8], window: usize, overlap: usize, p_max: usize) -> Vec<(usize, usize)> {
    let n = text.len();
    if n <= window {
        return vec![(0, n)];
    }
    let starts = patch_starts(text, p_max);
    // Largest patch start <= pos (patch_starts[0] == 0).
    let snap = |pos: usize| -> usize {
        match starts.binary_search(&pos) {
            Ok(i) => starts[i],
            Err(i) => starts[i.saturating_sub(1)],
        }
    };
    let mut out = Vec::new();
    let mut s = 0usize;
    loop {
        let e = if s + window >= n { n } else { snap(s + window) };
        // A single patch never exceeds p_max bytes, so e > s whenever window > p_max.
        let e = if e <= s { (s + window).min(n) } else { e };
        out.push((s, e));
        if e == n {
            break;
        }
        let next = snap(e.saturating_sub(overlap));
        s = if next > s { next } else { e };
    }
    out
}

/// Leaf indices of a subtree, in plan order.
fn leaves_of(node: &Node, out: &mut Vec<usize>) {
    match node {
        Node::Leaf(i) => out.push(*i),
        Node::Object(fields) => fields.iter().for_each(|(_, n)| leaves_of(n, out)),
        Node::Array(slots) => slots.iter().for_each(|n| leaves_of(n, out)),
    }
}

fn shift(p: &Prediction, off: usize) -> Prediction {
    match p {
        Prediction::Span { start, end } => Prediction::Span { start: start + off, end: end + off },
        other => other.clone(),
    }
}

/// Margin by which a leaf's best candidate beats abstention (> 0 means emit).
fn lead(d: &LeafDecision) -> Option<i64> {
    d.best_logit.map(|b| b - (d.null_logit + d.margin))
}

struct Merger<'a> {
    /// decisions[w][leaf], spans already absolute.
    decisions: &'a [Vec<LeafDecision>],
    out: Vec<Prediction>,
}

impl Merger<'_> {
    fn node(&mut self, node: &Node) {
        match node {
            Node::Leaf(i) => {
                let mut best: Option<(i64, &Prediction)> = None;
                for w in self.decisions {
                    let d = &w[*i];
                    if let (Some(l), Prediction::Span { .. } | Prediction::Choice(_)) = (lead(d), &d.prediction) {
                        if l > 0 && best.is_none_or(|(b, _)| l > b) {
                            best = Some((l, &d.prediction));
                        }
                    }
                }
                self.out[*i] = best.map(|(_, p)| p.clone()).unwrap_or(Prediction::Null);
            }
            Node::Object(fields) => fields.iter().for_each(|(_, n)| self.node(n)),
            Node::Array(slots) => {
                let shape: Vec<Vec<usize>> = slots
                    .iter()
                    .map(|s| {
                        let mut v = Vec::new();
                        leaves_of(s, &mut v);
                        v
                    })
                    .collect();
                // Collect present items in document order, deduplicated.
                let mut items: Vec<Vec<Prediction>> = Vec::new();
                for w in self.decisions {
                    for slot in &shape {
                        let preds: Vec<Prediction> = slot.iter().map(|&i| w[i].prediction.clone()).collect();
                        if preds.iter().any(|p| *p != Prediction::Null) && !items.contains(&preds) {
                            items.push(preds);
                        }
                    }
                }
                for (k, slot) in shape.iter().enumerate() {
                    for (j, &leaf) in slot.iter().enumerate() {
                        self.out[leaf] = items.get(k).map(|it| it[j].clone()).unwrap_or(Prediction::Null);
                    }
                }
            }
        }
    }
}

impl Model {
    /// Per-window decisions with absolute spans.
    pub fn decide_windows(&self, text: &[u8], plan: &FieldPlan) -> Result<Vec<Vec<LeafDecision>>> {
        if text.len() > MAX_TOTAL_BYTES {
            return Err(Error::Input(format!("document is {} bytes; limit is {MAX_TOTAL_BYTES}", text.len())));
        }
        let c = &self.config;
        let overlap = (2 * c.max_span).min(c.max_doc_bytes / 2);
        let mut all = Vec::new();
        for (s, e) in windows(text, c.max_doc_bytes, overlap, c.p_max) {
            let doc = self.encode_doc(&text[s..e])?;
            let mut ds = self.decide_with_doc(plan, &doc);
            for d in ds.iter_mut() {
                d.prediction = shift(&d.prediction, s);
                d.candidate = d.candidate.as_ref().map(|p| shift(p, s));
            }
            all.push(ds);
        }
        Ok(all)
    }
}

/// Merges per-window decisions into one prediction per leaf.
pub fn merge(plan: &FieldPlan, decisions: &[Vec<LeafDecision>]) -> Vec<Prediction> {
    if decisions.len() == 1 {
        return decisions[0].iter().map(|d| d.prediction.clone()).collect();
    }
    let mut m = Merger { decisions, out: vec![Prediction::Null; plan.leaves.len()] };
    m.node(&plan.root);
    m.out
}

impl Predictor for Model {
    fn predict(&self, text: &[u8], plan: &FieldPlan) -> Result<Vec<Prediction>> {
        Ok(merge(plan, &self.decide_windows(text, plan)?))
    }

    fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_and_align() {
        let text = "word ".repeat(1000);
        let t = text.as_bytes();
        let ws = windows(t, 512, 128, 8);
        assert_eq!(ws[0].0, 0);
        assert_eq!(ws.last().unwrap().1, t.len());
        let starts = patch_starts(t, 8);
        for w in ws.windows(2) {
            assert!(w[1].0 < w[0].1, "windows must overlap");
            assert!(w[0].1 - w[1].0 >= 128 - 8, "overlap too small");
            assert!(starts.binary_search(&w[1].0).is_ok(), "window start not a patch start");
        }
        for &(s, e) in &ws {
            assert!(e - s <= 512);
        }
        assert_eq!(windows(b"short", 512, 128, 8), vec![(0, 5)]);
    }
}
