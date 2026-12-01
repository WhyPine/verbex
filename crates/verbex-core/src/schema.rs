//! JSON Schema subset -> `FieldPlan` (DESIGN.md §7).

use crate::error::{Error, Result};
use serde_json::{Map, Value};

pub const DEFAULT_MAX_ITEMS: usize = 8;
pub const MAX_DEPTH: usize = 4;
pub const MAX_LEAVES: usize = 4096;

#[derive(Clone, Debug, PartialEq)]
pub enum LeafKind {
    String,
    Number,
    Integer,
    Date,
    Boolean,
    /// Allowed JSON values (strings, numbers or booleans).
    Enum(Vec<Value>),
}

impl LeafKind {
    pub fn name(&self) -> &'static str {
        match self {
            LeafKind::String => "string",
            LeafKind::Number => "number",
            LeafKind::Integer => "integer",
            LeafKind::Date => "date",
            LeafKind::Boolean => "boolean",
            LeafKind::Enum(_) => "enum",
        }
    }

    /// Choice kinds are answered by picking a candidate, not by pointing at a span.
    pub fn is_choice(&self) -> bool {
        matches!(self, LeafKind::Boolean | LeafKind::Enum(_))
    }

    /// Candidate values and the byte strings the model encodes for them.
    pub fn candidates(&self) -> Vec<(Value, String)> {
        match self {
            LeafKind::Boolean => vec![
                (Value::Bool(false), "false".into()),
                (Value::Bool(true), "true".into()),
            ],
            LeafKind::Enum(vals) => vals
                .iter()
                .map(|v| {
                    let text = match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    (v.clone(), text)
                })
                .collect(),
            _ => vec![],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathSeg {
    Key(String),
    Index(usize),
}

pub fn path_string(path: &[PathSeg]) -> String {
    let mut s = String::new();
    for seg in path {
        match seg {
            PathSeg::Key(k) => {
                if !s.is_empty() {
                    s.push('.');
                }
                s.push_str(k);
            }
            PathSeg::Index(i) => {
                s.push('[');
                s.push_str(&i.to_string());
                s.push(']');
            }
        }
    }
    s
}

#[derive(Clone, Debug)]
pub struct Leaf {
    pub path: Vec<PathSeg>,
    pub path_str: String,
    /// Byte string fed to the model: `path : description : kind`.
    pub query: String,
    pub kind: LeafKind,
    pub required: bool,
    /// Decimal separator override (`x-verbex-decimal`).
    pub decimal: Option<char>,
    /// Day-first date parsing (`x-verbex-dayfirst`).
    pub dayfirst: bool,
    /// Value constraints, enforced exactly after normalization.
    pub constraints: Constraints,
}

/// A compiled `pattern` (unanchored search, as in JSON Schema). Compared by source.
#[derive(Clone, Debug)]
pub struct Pattern(pub regex::Regex);

impl PartialEq for Pattern {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_str() == other.0.as_str()
    }
}
impl Eq for Pattern {}

/// Compiled-size cap for `pattern`, so a hostile schema cannot exhaust memory.
const PATTERN_SIZE_LIMIT: usize = 1 << 20;

/// `minimum`/`maximum` (exact decimal strings), string length bounds and `pattern`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Constraints {
    /// (bound, exclusive)
    pub minimum: Option<(String, bool)>,
    pub maximum: Option<(String, bool)>,
    pub min_length: Option<u64>,
    pub max_length: Option<u64>,
    pub pattern: Option<Pattern>,
}

impl Constraints {
    pub fn is_empty(&self) -> bool {
        *self == Constraints::default()
    }

    fn from_schema(obj: &Map<String, Value>, at: &str) -> Result<Self> {
        let num = |k: &str| -> Result<Option<String>> {
            match obj.get(k) {
                None | Some(Value::Bool(_)) => Ok(None),
                Some(Value::Number(n)) => Ok(Some(n.to_string())),
                Some(_) => Err(Error::Schema(format!("{at}: '{k}' must be a number"))),
            }
        };
        let len = |k: &str| -> Result<Option<u64>> {
            match obj.get(k) {
                None => Ok(None),
                Some(v) => v
                    .as_u64()
                    .map(Some)
                    .ok_or_else(|| Error::Schema(format!("{at}: '{k}' must be a non-negative integer"))),
            }
        };
        // Draft 2020-12: exclusiveMinimum is a number. Draft 4: a boolean modifying minimum.
        let bool_excl = |k: &str| obj.get(k).and_then(Value::as_bool).unwrap_or(false);
        let pick = |a: Option<(String, bool)>, b: Option<(String, bool)>, want_larger: bool| match (a, b) {
            (Some(x), Some(y)) => {
                let o = crate::normalize::cmp_decimal(&y.0, &x.0);
                Some(if (want_larger && o.is_ge()) || (!want_larger && o.is_le()) { y } else { x })
            }
            (x, y) => x.or(y),
        };
        let minimum = pick(
            num("minimum")?.map(|m| (m, bool_excl("exclusiveMinimum"))),
            num("exclusiveMinimum")?.map(|m| (m, true)),
            true,
        );
        let maximum = pick(
            num("maximum")?.map(|m| (m, bool_excl("exclusiveMaximum"))),
            num("exclusiveMaximum")?.map(|m| (m, true)),
            false,
        );
        let pattern = match obj.get("pattern") {
            None => None,
            Some(Value::String(src)) => Some(Pattern(
                regex::RegexBuilder::new(src)
                    .size_limit(PATTERN_SIZE_LIMIT)
                    .build()
                    .map_err(|e| Error::Schema(format!("{at}: unsupported 'pattern' {src:?}: {e}")))?,
            )),
            Some(_) => return Err(Error::Schema(format!("{at}: 'pattern' must be a string"))),
        };
        Ok(Constraints { minimum, maximum, min_length: len("minLength")?, max_length: len("maxLength")?, pattern })
    }

    /// Checks a normalized value; returns the violated keyword, if any.
    pub fn violation(&self, kind: &LeafKind, value: &str) -> Option<&'static str> {
        use crate::normalize::cmp_decimal;
        match kind {
            LeafKind::Number | LeafKind::Integer => {
                if let Some((m, excl)) = &self.minimum {
                    let c = cmp_decimal(value, m);
                    if c.is_lt() || (*excl && c.is_eq()) {
                        return Some(if *excl { "exclusiveMinimum" } else { "minimum" });
                    }
                }
                if let Some((m, excl)) = &self.maximum {
                    let c = cmp_decimal(value, m);
                    if c.is_gt() || (*excl && c.is_eq()) {
                        return Some(if *excl { "exclusiveMaximum" } else { "maximum" });
                    }
                }
                None
            }
            LeafKind::String | LeafKind::Date => {
                let n = value.chars().count() as u64;
                if self.min_length.is_some_and(|m| n < m) {
                    return Some("minLength");
                }
                if self.max_length.is_some_and(|m| n > m) {
                    return Some("maxLength");
                }
                if self.pattern.as_ref().is_some_and(|p| !p.0.is_match(value)) {
                    return Some("pattern");
                }
                None
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Node {
    Object(Vec<(String, Node)>),
    Array(Vec<Node>),
    Leaf(usize),
}

#[derive(Clone, Debug)]
pub struct FieldPlan {
    pub root: Node,
    pub leaves: Vec<Leaf>,
    /// Non-fatal notes (ignored validation keywords etc.).
    pub warnings: Vec<String>,
}

const ANNOTATIONS: &[&str] = &[
    "description", "title", "$schema", "$id", "$comment", "default", "examples",
    "readOnly", "writeOnly", "deprecated", "required", "$defs", "definitions",
];
const IGNORED_VALIDATION: &[&str] = &["minItems", "uniqueItems", "multipleOf"];
/// Enforced after normalization (see `Constraints`).
const ENFORCED_VALIDATION: &[&str] = &[
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength", "pattern",
];
const STRUCTURAL: &[&str] = &[
    "type", "properties", "items", "enum", "format", "$ref", "anyOf", "oneOf",
    "additionalProperties", "maxItems",
];

struct Compiler<'a> {
    root_schema: &'a Value,
    leaves: Vec<Leaf>,
    warnings: Vec<String>,
    ref_stack: Vec<String>,
}

/// Inherited per-field options.
#[derive(Clone, Default)]
struct Ctx {
    description: Option<String>,
    decimal: Option<char>,
    dayfirst: bool,
}

pub fn compile(schema: &Value) -> Result<FieldPlan> {
    let mut c = Compiler { root_schema: schema, leaves: vec![], warnings: vec![], ref_stack: vec![] };
    let root = c.node(schema, &mut vec![], false, 0, Ctx::default())?;
    if !matches!(root, Node::Object(_)) {
        return Err(Error::Schema("root schema must be an object".into()));
    }
    Ok(FieldPlan { root, leaves: c.leaves, warnings: c.warnings })
}

/// JSON description of a compiled plan, for training tooling. Training must
/// use this (not a re-implementation) so that query strings match exactly.
pub fn plan_json(plan: &FieldPlan) -> Value {
    let leaves: Vec<Value> = plan
        .leaves
        .iter()
        .map(|l| {
            serde_json::json!({
                "path": l.path_str,
                "query": l.query,
                "kind": l.kind.name(),
                "candidates": l.kind.candidates().into_iter().map(|(v, t)| serde_json::json!({"value": v, "text": t})).collect::<Vec<_>>(),
                "required": l.required,
            })
        })
        .collect();
    serde_json::json!({"leaves": leaves, "warnings": plan.warnings})
}

pub fn compile_str(schema: &str) -> Result<FieldPlan> {
    let v: Value = serde_json::from_str(schema).map_err(|e| Error::Schema(format!("invalid JSON: {e}")))?;
    compile(&v)
}

impl<'a> Compiler<'a> {
    fn resolve_ref(&self, r: &str) -> Result<&'a Value> {
        let name = r
            .strip_prefix("#/$defs/")
            .map(|n| ("$defs", n))
            .or_else(|| r.strip_prefix("#/definitions/").map(|n| ("definitions", n)))
            .ok_or_else(|| Error::Schema(format!("only local $ref into $defs/definitions supported: {r}")))?;
        self.root_schema
            .get(name.0)
            .and_then(|d| d.get(name.1))
            .ok_or_else(|| Error::Schema(format!("unresolved $ref {r}")))
    }

    fn check_keywords(&mut self, obj: &Map<String, Value>, at: &str) -> Result<()> {
        for k in obj.keys() {
            if STRUCTURAL.contains(&k.as_str())
                || ANNOTATIONS.contains(&k.as_str())
                || ENFORCED_VALIDATION.contains(&k.as_str())
                || k.starts_with("x-verbex-")
            {
                continue;
            }
            if IGNORED_VALIDATION.contains(&k.as_str()) {
                self.warnings.push(format!("{at}: validation keyword '{k}' is not enforced"));
                continue;
            }
            return Err(Error::Schema(format!("{at}: unsupported keyword '{k}'")));
        }
        if let Some(ap) = obj.get("additionalProperties") {
            if !ap.is_boolean() {
                return Err(Error::Schema(format!("{at}: additionalProperties must be a boolean")));
            }
        }
        Ok(())
    }

    /// Strips `null` alternatives; returns the single non-null schema.
    fn unwrap_nullable(&self, obj: &'a Map<String, Value>, at: &str) -> Result<Option<&'a Value>> {
        for key in ["anyOf", "oneOf"] {
            if let Some(alts) = obj.get(key) {
                let alts = alts.as_array().ok_or_else(|| Error::Schema(format!("{at}: {key} must be an array")))?;
                let non_null: Vec<&Value> = alts
                    .iter()
                    .filter(|a| a.get("type").and_then(Value::as_str) != Some("null"))
                    .collect();
                if non_null.len() != 1 {
                    return Err(Error::Schema(format!(
                        "{at}: {key} is only supported as (one type | null)"
                    )));
                }
                return Ok(Some(non_null[0]));
            }
        }
        Ok(None)
    }

    fn node(&mut self, schema: &'a Value, path: &mut Vec<PathSeg>, required: bool, depth: usize, mut ctx: Ctx) -> Result<Node> {
        let at = if path.is_empty() { "<root>".to_string() } else { path_string(path) };
        let obj = schema.as_object().ok_or_else(|| Error::Schema(format!("{at}: schema must be an object")))?;
        self.check_keywords(obj, &at)?;

        // Inherit annotations from wrappers ($ref / anyOf) while descending.
        if let Some(d) = obj.get("description").or_else(|| obj.get("title")).and_then(Value::as_str) {
            if ctx.description.is_none() {
                ctx.description = Some(d.to_string());
            }
        }
        if let Some(d) = obj.get("x-verbex-decimal").and_then(Value::as_str) {
            ctx.decimal = d.chars().next();
        }
        if let Some(b) = obj.get("x-verbex-dayfirst").and_then(Value::as_bool) {
            ctx.dayfirst = b;
        }

        if let Some(r) = obj.get("$ref").and_then(Value::as_str) {
            if self.ref_stack.iter().any(|x| x == r) {
                return Err(Error::Schema(format!("{at}: recursive $ref {r} is not supported")));
            }
            let target = self.resolve_ref(r)?;
            self.ref_stack.push(r.to_string());
            let n = self.node(target, path, required, depth, ctx);
            self.ref_stack.pop();
            return n;
        }
        if let Some(inner) = self.unwrap_nullable(obj, &at)? {
            return self.node(inner, path, required, depth, ctx);
        }

        let ty = match obj.get("type") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(ts)) => {
                let non_null: Vec<&str> = ts.iter().filter_map(Value::as_str).filter(|t| *t != "null").collect();
                if non_null.len() != 1 {
                    return Err(Error::Schema(format!("{at}: type arrays must be [T, \"null\"]")));
                }
                non_null[0].to_string()
            }
            None if obj.contains_key("properties") => "object".into(),
            None if obj.contains_key("enum") => "enum".into(),
            _ => return Err(Error::Schema(format!("{at}: missing or invalid 'type'"))),
        };

        if let Some(e) = obj.get("enum") {
            let vals = e.as_array().ok_or_else(|| Error::Schema(format!("{at}: enum must be an array")))?;
            let vals: Vec<Value> = vals.iter().filter(|v| !v.is_null()).cloned().collect();
            if vals.is_empty() || vals.iter().any(|v| v.is_object() || v.is_array()) {
                return Err(Error::Schema(format!("{at}: enum values must be non-empty scalars")));
            }
            return self.leaf(path, LeafKind::Enum(vals), required, ctx, Constraints::default());
        }

        match ty.as_str() {
            "object" => {
                if depth >= MAX_DEPTH {
                    return Err(Error::Schema(format!("{at}: nesting deeper than {MAX_DEPTH}")));
                }
                let props = obj
                    .get("properties")
                    .and_then(Value::as_object)
                    .ok_or_else(|| Error::Schema(format!("{at}: object needs 'properties'")))?;
                let req: Vec<&str> = obj
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let mut fields = Vec::with_capacity(props.len());
                for (k, sub) in props {
                    path.push(PathSeg::Key(k.clone()));
                    let child_ctx = Ctx { description: None, ..ctx.clone() };
                    let n = self.node(sub, path, req.contains(&k.as_str()), depth + 1, child_ctx)?;
                    path.pop();
                    fields.push((k.clone(), n));
                }
                Ok(Node::Object(fields))
            }
            "array" => {
                if depth >= MAX_DEPTH {
                    return Err(Error::Schema(format!("{at}: nesting deeper than {MAX_DEPTH}")));
                }
                let items = obj
                    .get("items")
                    .ok_or_else(|| Error::Schema(format!("{at}: array needs 'items'")))?;
                if !items.is_object() {
                    return Err(Error::Schema(format!("{at}: tuple 'items' not supported")));
                }
                let k = obj
                    .get("x-verbex-max-items")
                    .or_else(|| obj.get("maxItems"))
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .unwrap_or(DEFAULT_MAX_ITEMS)
                    .clamp(1, 64);
                let mut slots = Vec::with_capacity(k);
                for i in 0..k {
                    path.push(PathSeg::Index(i));
                    let n = self.node(items, path, false, depth + 1, ctx.clone())?;
                    path.pop();
                    if matches!(n, Node::Array(_)) {
                        return Err(Error::Schema(format!("{at}: arrays of arrays are not supported")));
                    }
                    slots.push(n);
                }
                Ok(Node::Array(slots))
            }
            "string" => {
                let kind = match obj.get("format").and_then(Value::as_str) {
                    Some("date") => LeafKind::Date,
                    None => LeafKind::String,
                    Some(f) => {
                        self.warnings.push(format!("{at}: format '{f}' treated as plain string"));
                        LeafKind::String
                    }
                };
                let cons = Constraints::from_schema(obj, &at)?;
                self.leaf(path, kind, required, ctx, cons)
            }
            "number" => {
                let cons = Constraints::from_schema(obj, &at)?;
                self.leaf(path, LeafKind::Number, required, ctx, cons)
            }
            "integer" => {
                let cons = Constraints::from_schema(obj, &at)?;
                self.leaf(path, LeafKind::Integer, required, ctx, cons)
            }
            "boolean" => self.leaf(path, LeafKind::Boolean, required, ctx, Constraints::default()),
            other => Err(Error::Schema(format!("{at}: unsupported type '{other}'"))),
        }
    }

    fn leaf(&mut self, path: &[PathSeg], kind: LeafKind, required: bool, ctx: Ctx, constraints: Constraints) -> Result<Node> {
        if self.leaves.len() >= MAX_LEAVES {
            return Err(Error::Schema(format!("schema expands to more than {MAX_LEAVES} leaves")));
        }
        let path_str = path_string(path);
        let desc = ctx.description.unwrap_or_default();
        let query = format!("{path_str} : {desc} : {}", kind.name());
        self.leaves.push(Leaf {
            path: path.to_vec(),
            path_str,
            query,
            kind,
            required,
            decimal: ctx.decimal,
            dayfirst: ctx.dayfirst,
            constraints,
        });
        Ok(Node::Leaf(self.leaves.len() - 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pydantic_style() {
        let s = json!({
            "$defs": {"Item": {"type": "object", "properties": {
                "name": {"type": "string", "description": "Item name"},
                "price": {"anyOf": [{"type": "number"}, {"type": "null"}], "description": "Unit price"}
            }}},
            "type": "object",
            "required": ["vendor"],
            "properties": {
                "vendor": {"type": "string"},
                "date": {"type": "string", "format": "date"},
                "status": {"enum": ["paid", "unpaid"]},
                "items": {"type": "array", "items": {"$ref": "#/$defs/Item"}, "maxItems": 2}
            }
        });
        let p = compile(&s).unwrap();
        let paths: Vec<_> = p.leaves.iter().map(|l| l.path_str.as_str()).collect();
        assert_eq!(paths, vec!["vendor", "date", "status", "items[0].name", "items[0].price", "items[1].name", "items[1].price"]);
        assert_eq!(p.leaves[4].query, "items[0].price : Unit price : number");
        assert!(p.leaves[0].required);
        assert_eq!(p.leaves[1].kind, LeafKind::Date);
    }

    #[test]
    fn rejects_unknown() {
        let s = json!({"type": "object", "properties": {"a": {"type": "string", "not": {}}}});
        assert!(compile(&s).is_err());
        // Look-around is not in the linear-time regex dialect: rejected at compile time, never ignored.
        let s = json!({"type": "object", "properties": {"a": {"type": "string", "pattern": "(?=x)"}}});
        assert!(compile(&s).is_err());
        let s = json!({"type": "object", "properties": {"a": {"allOf": []}}});
        assert!(compile(&s).is_err());
    }

    #[test]
    fn pattern_is_enforced() {
        let s = json!({"type": "object", "properties": {
            "invoice": {"type": "string", "pattern": "^INV-[0-9]{4}$"},
            "zip": {"type": "string", "pattern": "[0-9]{5}"}
        }});
        let p = compile(&s).unwrap();
        let (inv, zip) = (&p.leaves[0], &p.leaves[1]);
        assert_eq!(inv.constraints.violation(&inv.kind, "INV-0042"), None);
        assert_eq!(inv.constraints.violation(&inv.kind, "INV-42"), Some("pattern"));
        assert_eq!(zip.constraints.violation(&zip.kind, "ZIP 90210"), None); // unanchored, as in JSON Schema
        assert_eq!(zip.constraints.violation(&zip.kind, "9021"), Some("pattern"));
    }

    #[test]
    fn rejects_recursion() {
        let s = json!({"$defs": {"N": {"type": "object", "properties": {"next": {"$ref": "#/$defs/N"}}}},
                       "$ref": "#/$defs/N"});
        assert!(compile(&s).is_err());
    }
}
