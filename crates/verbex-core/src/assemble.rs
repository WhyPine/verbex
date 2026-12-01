//! Predictions -> nested JSON + provenance (DESIGN.md §6).

use crate::canonical::OutValue;
use crate::normalize::{parse_date, parse_number};
use crate::predict::Prediction;
use crate::schema::{FieldPlan, Leaf, LeafKind, Node};
use serde::Serialize;

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Provenance {
    /// Output path, e.g. `items[0].price` (array indices after compaction).
    pub path: String,
    /// Byte offsets into the input, `[start, end)`.
    pub start: usize,
    pub end: usize,
    /// The exact source text.
    pub text: String,
}

#[derive(Debug, Default)]
pub struct Assembled {
    pub data: Option<OutValue>,
    pub provenance: Vec<Provenance>,
    pub warnings: Vec<String>,
    /// Output paths of `required` fields that came out null, in schema order.
    pub missing_required: Vec<String>,
}

#[inline]
fn is_cont(b: u8) -> bool {
    (b & 0xC0) == 0x80
}

/// Widens a span to UTF-8 character boundaries and trims ASCII whitespace.
/// Returns `None` for empty or invalid spans.
pub fn snap_span(text: &[u8], start: usize, end: usize) -> Option<(usize, usize)> {
    if start >= end || end > text.len() {
        return None;
    }
    let (mut s, mut e) = (start, end);
    while s > 0 && is_cont(text[s]) {
        s -= 1;
    }
    while e < text.len() && is_cont(text[e]) {
        e += 1;
    }
    while s < e && text[s].is_ascii_whitespace() {
        s += 1;
    }
    while e > s && text[e - 1].is_ascii_whitespace() {
        e -= 1;
    }
    if s >= e || std::str::from_utf8(&text[s..e]).is_err() {
        return None;
    }
    Some((s, e))
}

/// True if `[s, e)` starts or ends inside an ASCII alphanumeric run, e.g. "7.99"
/// taken from "9707.99". Such a span cannot be a faithful reading of a number
/// or date, so typed leaves reject it (abstain) instead of emitting a wrong value.
pub fn cuts_token(text: &[u8], s: usize, e: usize) -> bool {
    let an = |b: u8| b.is_ascii_alphanumeric();
    (s > 0 && an(text[s - 1]) && an(text[s])) || (e < text.len() && e > 0 && an(text[e - 1]) && an(text[e]))
}

/// Typed value of a span's text for this leaf (None if it does not parse).
pub fn normalize_raw(leaf: &Leaf, raw: &str) -> Option<OutValue> {
    match &leaf.kind {
        LeafKind::String => Some(OutValue::Str(raw.to_string())),
        LeafKind::Number => parse_number(raw, leaf.decimal, false).map(OutValue::Num),
        LeafKind::Integer => parse_number(raw, leaf.decimal, true).map(OutValue::Num),
        LeafKind::Date => parse_date(raw, leaf.dayfirst).map(OutValue::Str),
        LeafKind::Boolean | LeafKind::Enum(_) => None,
    }
}

/// The value the engine would emit for `pred` on `leaf`, as canonical JSON
/// (`None` if it would be null). Used for calibration.
pub fn emitted_value(leaf: &Leaf, pred: &Prediction, text: &[u8]) -> Option<String> {
    match resolve_leaf(leaf, pred, text, &mut Vec::new()) {
        LeafValue::Value(v, _) => Some(crate::canonical::to_canonical(&v)),
        LeafValue::Null => None,
    }
}

/// Resolved value of one leaf, before placement in the tree.
enum LeafValue {
    Null,
    Value(OutValue, Option<(usize, usize, String)>),
}

fn resolve_leaf(leaf: &Leaf, pred: &Prediction, text: &[u8], warnings: &mut Vec<String>) -> LeafValue {
    match pred {
        Prediction::Null => LeafValue::Null,
        Prediction::Choice(k) => {
            let cands = leaf.kind.candidates();
            match cands.get(*k) {
                Some((v, _)) if leaf.kind.is_choice() => LeafValue::Value(OutValue::from_scalar(v), None),
                _ => {
                    warnings.push(format!("{}: invalid choice index {k}", leaf.path_str));
                    LeafValue::Null
                }
            }
        }
        Prediction::Span { start, end } => {
            if leaf.kind.is_choice() {
                warnings.push(format!("{}: span predicted for a choice field", leaf.path_str));
                return LeafValue::Null;
            }
            let Some((s, e)) = snap_span(text, *start, *end) else {
                warnings.push(format!("{}: empty or non-UTF-8 span {start}..{end}", leaf.path_str));
                return LeafValue::Null;
            };
            if matches!(leaf.kind, LeafKind::Number | LeafKind::Integer | LeafKind::Date) && cuts_token(text, s, e) {
                warnings.push(format!(
                    "{}: span {s}..{e} cuts through a number or word; set to null",
                    leaf.path_str
                ));
                return LeafValue::Null;
            }
            let raw = std::str::from_utf8(&text[s..e]).unwrap().to_string();
            match normalize_raw(leaf, &raw) {
                Some(v) if !leaf.constraints.is_empty() => {
                    let text = match &v {
                        OutValue::Num(n) | OutValue::Str(n) => n.as_str(),
                        _ => "",
                    };
                    match leaf.constraints.violation(&leaf.kind, text) {
                        None => LeafValue::Value(v, Some((s, e, raw))),
                        Some(kw) => {
                            warnings.push(format!("{}: value {:?} violates '{kw}'; set to null", leaf.path_str, raw));
                            LeafValue::Null
                        }
                    }
                }
                Some(v) => LeafValue::Value(v, Some((s, e, raw))),
                None => {
                    warnings.push(format!(
                        "{}: could not parse {:?} as {}; set to null",
                        leaf.path_str,
                        raw,
                        leaf.kind.name()
                    ));
                    LeafValue::Null
                }
            }
        }
    }
}

struct Ctx<'a> {
    plan: &'a FieldPlan,
    values: Vec<Option<LeafValue>>,
    out: Assembled,
}

fn join(prefix: &str, key: &str) -> String {
    if prefix.is_empty() { key.to_string() } else { format!("{prefix}.{key}") }
}

/// Builds the subtree; returns (value, has_any_non_null_leaf).
fn build(node: &Node, out_path: &str, cx: &mut Ctx) -> (OutValue, bool) {
    match node {
        Node::Leaf(i) => {
            let leaf = &cx.plan.leaves[*i];
            match cx.values[*i].take() {
                Some(LeafValue::Value(v, prov)) => {
                    if let Some((s, e, text)) = prov {
                        cx.out.provenance.push(Provenance { path: out_path.to_string(), start: s, end: e, text });
                    }
                    (v, true)
                }
                _ => {
                    if leaf.required {
                        cx.out.warnings.push(format!("{out_path}: required field not found in input (left null)"));
                        cx.out.missing_required.push(out_path.to_string());
                    }
                    (OutValue::Null, false)
                }
            }
        }
        Node::Object(fields) => {
            let mut any = false;
            let mut obj = Vec::with_capacity(fields.len());
            for (k, child) in fields {
                let (v, has) = build(child, &join(out_path, k), cx);
                any |= has;
                obj.push((k.clone(), v));
            }
            (OutValue::Obj(obj), any)
        }
        Node::Array(slots) => {
            let mut items = Vec::new();
            for slot in slots {
                // Build into a scratch context so absent slots leave no trace.
                let path = format!("{out_path}[{}]", items.len());
                let mark_p = cx.out.provenance.len();
                let mark_w = cx.out.warnings.len();
                let mark_r = cx.out.missing_required.len();
                let (v, has) = build(slot, &path, cx);
                if has {
                    items.push(v);
                } else {
                    cx.out.provenance.truncate(mark_p);
                    cx.out.warnings.truncate(mark_w);
                    cx.out.missing_required.truncate(mark_r);
                }
            }
            let any = !items.is_empty();
            (OutValue::Arr(items), any)
        }
    }
}

/// Assembles predictions (one per leaf, in plan order) into the output tree.
pub fn assemble(plan: &FieldPlan, text: &[u8], preds: &[Prediction]) -> Assembled {
    let mut warnings = Vec::new();
    let values = plan
        .leaves
        .iter()
        .zip(preds)
        .map(|(leaf, p)| Some(resolve_leaf(leaf, p, text, &mut warnings)))
        .collect();
    let mut cx = Ctx { plan, values, out: Assembled { warnings, ..Default::default() } };
    let (data, _) = build(&plan.root, "", &mut cx);
    cx.out.data = Some(data);
    cx.out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapping() {
        let t = "  café ".as_bytes(); // é = 2 bytes at 5..7
        assert_eq!(snap_span(t, 0, 6), Some((2, 7)));
        assert_eq!(snap_span(t, 0, 2), None);
        assert_eq!(snap_span(t, 3, 3), None);
        assert_eq!(snap_span(t, 0, 99), None);
    }
}
