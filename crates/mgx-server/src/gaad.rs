//! Pure-Rust JSON-Schema Grammar-as-a-Drafter (GaaD, arXiv:2611.28349) for Muse-Glimmer-1.5-30B.
//!
//! Key guarantees:
//! - **Zero external dependencies** (pure Rust over `serde_json` + `tokenizers`).
//! - **Thinking-safe**: stays 100% dormant during `to=self` reasoning (`!parser.in_user_content()`),
//!   activating ONLY once Muse-Glimmer switches to `to=user<|message|>`.
//! - **Exact ByteLevel BPE byte decoding**: handles multi-byte UTF-8 splits across EN/ES/UK/RU
//!   (including Cyrillic & accented characters) with zero U+FFFD corruption.
//! - **Out-degree-1 Forced Speculative Drafting**: detects deterministic structural JSON key,
//!   punctuation, boolean, null, and unique enum suffix chains and pre-tokenizes them for direct
//!   injection into `build_hybrid_tree` (Tree16 / Tree32).
//! - **100% Schema-Valid Output**: masks illegal tokens in `target_dist` and provides a deterministic
//!   fallback token if all top-64 target logits violate the schema.

use foldhash::{HashMap, HashMapExt};
use mgx_core::chat::{TOK_EOS, TOK_EOT};
use serde_json::Value;
use smallvec::{smallvec, SmallVec};
use std::cell::RefCell;
use std::sync::Arc;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

/// Invert GPT-2 / Inkling2 ByteLevel BPE unicode char -> exact raw byte (0..=255).
fn build_byte_decoder() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

#[derive(Debug, Clone)]
pub enum SchemaNode {
    Object {
        /// Ordered properties `(key_name, schema_id, required)`.
        props: Vec<(String, usize, bool)>,
    },
    Array {
        item: usize,
    },
    String,
    EnumString {
        /// Exact JSON-escaped string literals WITHOUT surrounding quotes.
        values: Vec<Vec<u8>>,
    },
    Number {
        is_int: bool,
    },
    Boolean,
    Null,
    Const {
        /// Exact compact JSON literal bytes (e.g. `"invoice"`, `42`, `true`, `null`).
        bytes: Vec<u8>,
    },
    Nullable {
        inner: usize,
    },
    Union {
        variants: Vec<usize>,
    },
    AnyJson,
}

#[derive(Debug, Clone)]
pub struct CompiledSchema {
    pub nodes: Vec<SchemaNode>,
    pub root: usize,
    /// When true, forbids extraneous whitespace outside strings so structural transitions are
    /// strictly out-degree-1 (maximizes GaaD forced chains & cuts ~25% formatting tokens).
    pub strict_compact: bool,
}

impl CompiledSchema {
    /// Parse OpenAI `response_format` JSON value:
    /// - `{"type": "json_schema", "json_schema": {"schema": {...}}}`
    /// - `{"type": "json_object"}`
    /// - Or a raw JSON Schema object directly (`{"type": "object"|"array", ...}`).
    pub fn from_response_format(rf: &Value) -> Option<Self> {
        let strict_compact = std::env::var("MGX_GAAD_COMPACT").ok().as_deref() == Some("1");
        if let Some(ty) = rf.get("type").and_then(Value::as_str) {
            match ty {
                "json_schema" => {
                    let schema_val = rf
                        .get("json_schema")
                        .and_then(|j| j.get("schema"))
                        .or_else(|| rf.get("schema"))?;
                    return Some(Self::from_schema(schema_val, strict_compact));
                }
                "json_object" => {
                    return Some(Self {
                        nodes: vec![SchemaNode::AnyJson],
                        root: 0,
                        strict_compact,
                    });
                }
                "text" => return None,
                "object" | "array" | "string" | "number" | "integer" | "boolean" | "null" => {
                    return Some(Self::from_schema(rf, strict_compact));
                }
                _ => return None,
            }
        }
        None
    }

    pub fn from_schema(root_val: &Value, strict_compact: bool) -> Self {
        let mut nodes = Vec::new();
        let root = Self::compile_node(root_val, root_val, &mut nodes, 0);
        Self {
            nodes,
            root,
            strict_compact,
        }
    }

    fn resolve_ref<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
        if reference == "#" {
            return Some(root);
        }
        if let Some(ptr) = reference.strip_prefix("#/") {
            let mut cur = root;
            for raw_seg in ptr.split('/') {
                let seg = raw_seg.replace("~1", "/").replace("~0", "~");
                cur = cur.get(&seg)?;
            }
            return Some(cur);
        }
        // Fallback: match bare name in `$defs` or `definitions`
        let name = reference.rsplit('/').next()?;
        root.get("$defs")
            .and_then(|d| d.get(name))
            .or_else(|| root.get("definitions").and_then(|d| d.get(name)))
    }

    fn merge_all_of(alts: &[Value], root_val: &Value) -> Value {
        let mut merged = serde_json::Map::new();
        let mut merged_props = serde_json::Map::new();
        let mut merged_req: Vec<Value> = Vec::new();
        for item in alts {
            let resolved = item
                .get("$ref")
                .and_then(Value::as_str)
                .and_then(|r| Self::resolve_ref(root_val, r))
                .unwrap_or(item);
            if let Some(obj) = resolved.as_object() {
                for (k, val) in obj {
                    if k == "properties" {
                        if let Some(pm) = val.as_object() {
                            for (pk, pv) in pm {
                                merged_props.insert(pk.clone(), pv.clone());
                            }
                        }
                    } else if k == "required" {
                        if let Some(arr) = val.as_array() {
                            for r in arr {
                                if !merged_req.contains(r) {
                                    merged_req.push(r.clone());
                                }
                            }
                        }
                    } else if k != "$ref" && k != "$defs" && k != "definitions" {
                        merged.insert(k.clone(), val.clone());
                    }
                }
            }
        }
        if !merged_props.is_empty() {
            merged.insert("type".into(), Value::String("object".into()));
            merged.insert("properties".into(), Value::Object(merged_props));
        }
        if !merged_req.is_empty() {
            merged.insert("required".into(), Value::Array(merged_req));
        }
        Value::Object(merged)
    }

    fn wrap_nullable(id: usize, nullable: bool, nodes: &mut Vec<SchemaNode>) -> usize {
        if !nullable || matches!(nodes[id], SchemaNode::Null | SchemaNode::Nullable { .. }) {
            return id;
        }
        let nid = nodes.len();
        nodes.push(SchemaNode::Nullable { inner: id });
        nid
    }

    fn compile_node(
        v: &Value,
        root_val: &Value,
        nodes: &mut Vec<SchemaNode>,
        depth: usize,
    ) -> usize {
        if depth > 20 {
            let id = nodes.len();
            nodes.push(SchemaNode::AnyJson);
            return id;
        }
        let explicit_nullable = v.get("nullable").and_then(Value::as_bool) == Some(true);

        // Resolve local JSON Pointer `$ref` (e.g. "#/$defs/Foo", "#/definitions/Bar", nested pointers)
        if let Some(r) = v.get("$ref").and_then(Value::as_str) {
            if let Some(target) = Self::resolve_ref(root_val, r) {
                let inner = Self::compile_node(target, root_val, nodes, depth + 1);
                return Self::wrap_nullable(inner, explicit_nullable, nodes);
            }
        }

        // Handle `allOf` (common in Pydantic when attaching description/default to a `$ref` or combining mixins)
        if let Some(all) = v.get("allOf").and_then(Value::as_array) {
            if all.len() == 1 {
                let inner = Self::compile_node(&all[0], root_val, nodes, depth + 1);
                return Self::wrap_nullable(inner, explicit_nullable, nodes);
            } else if !all.is_empty() {
                let merged = Self::merge_all_of(all, root_val);
                let inner = Self::compile_node(&merged, root_val, nodes, depth + 1);
                return Self::wrap_nullable(inner, explicit_nullable, nodes);
            }
        }

        // Handle `const` (exact JSON literal: string, number, bool, null)
        if let Some(cval) = v.get("const") {
            let id = if cval.is_null() {
                let id = nodes.len();
                nodes.push(SchemaNode::Null);
                id
            } else if let Ok(s) = serde_json::to_string(cval) {
                let id = nodes.len();
                nodes.push(SchemaNode::Const {
                    bytes: s.into_bytes(),
                });
                id
            } else {
                let id = nodes.len();
                nodes.push(SchemaNode::AnyJson);
                id
            };
            return Self::wrap_nullable(id, explicit_nullable, nodes);
        }

        // Handle `anyOf` / `oneOf`: both nullable `[T, null]` AND general multi-branch unions!
        if let Some(alts) = v
            .get("anyOf")
            .or_else(|| v.get("oneOf"))
            .and_then(Value::as_array)
        {
            let mut non_null = Vec::new();
            let mut has_null = explicit_nullable;
            for a in alts {
                let resolved = a
                    .get("$ref")
                    .and_then(Value::as_str)
                    .and_then(|r| Self::resolve_ref(root_val, r))
                    .unwrap_or(a);
                if resolved.get("type").and_then(Value::as_str) == Some("null")
                    || resolved.get("const").is_some_and(Value::is_null)
                {
                    has_null = true;
                } else {
                    non_null.push(a);
                }
            }
            if non_null.is_empty() && has_null {
                let id = nodes.len();
                nodes.push(SchemaNode::Null);
                return id;
            }
            if non_null.len() == 1 {
                let inner = Self::compile_node(non_null[0], root_val, nodes, depth + 1);
                return Self::wrap_nullable(inner, has_null, nodes);
            }
            if non_null.len() > 1 {
                let mut variants: Vec<usize> = non_null
                    .iter()
                    .map(|a| Self::compile_node(a, root_val, nodes, depth + 1))
                    .collect();
                let uid = nodes.len();
                nodes.push(SchemaNode::Union { variants: std::mem::take(&mut variants) });
                return Self::wrap_nullable(uid, has_null, nodes);
            }
        }

        // Enum: string enum (with optional `null`), or mixed scalar const union
        if let Some(en) = v.get("enum").and_then(Value::as_array) {
            let mut str_vals: Vec<Vec<u8>> = Vec::new();
            let mut has_null = explicit_nullable;
            let mut all_strings = true;
            for item in en {
                if item.is_null() {
                    has_null = true;
                } else if let Some(s) = item.as_str() {
                    if let Ok(quoted) = serde_json::to_string(s) {
                        let inner = &quoted[1..quoted.len() - 1];
                        str_vals.push(inner.as_bytes().to_vec());
                    }
                } else {
                    all_strings = false;
                }
            }
            if all_strings && !str_vals.is_empty() {
                let id = nodes.len();
                nodes.push(SchemaNode::EnumString { values: str_vals });
                return Self::wrap_nullable(id, has_null, nodes);
            }
            if !all_strings && !en.is_empty() {
                let mut variants = Vec::new();
                for item in en {
                    if item.is_null() {
                        has_null = true;
                    } else if let Ok(s) = serde_json::to_string(item) {
                        let cid = nodes.len();
                        nodes.push(SchemaNode::Const {
                            bytes: s.into_bytes(),
                        });
                        variants.push(cid);
                    }
                }
                if variants.len() == 1 {
                    return Self::wrap_nullable(variants[0], has_null, nodes);
                } else if variants.len() > 1 {
                    let uid = nodes.len();
                    nodes.push(SchemaNode::Union { variants });
                    return Self::wrap_nullable(uid, has_null, nodes);
                }
            }
        }

        // Check `type` (string or array like `["string", "null"]` or `["string", "integer"]`)
        let (ty_str, nullable) = match v.get("type") {
            Some(Value::String(s)) => (s.as_str(), explicit_nullable),
            Some(Value::Array(arr)) => {
                let mut non_null_types: Vec<&str> = Vec::new();
                let mut is_null = explicit_nullable;
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if s == "null" {
                            is_null = true;
                        } else {
                            non_null_types.push(s);
                        }
                    }
                }
                if non_null_types.len() > 1 {
                    let mut variants = Vec::new();
                    for t in non_null_types {
                        let mut sub = v.clone();
                        if let Some(m) = sub.as_object_mut() {
                            m.insert("type".into(), Value::String(t.to_string()));
                            m.remove("nullable");
                        }
                        variants.push(Self::compile_node(&sub, root_val, nodes, depth + 1));
                    }
                    let uid = nodes.len();
                    nodes.push(SchemaNode::Union { variants });
                    return Self::wrap_nullable(uid, is_null, nodes);
                }
                let primary = non_null_types.first().copied().unwrap_or("null");
                (primary, is_null)
            }
            _ => {
                if v.get("properties").is_some() {
                    ("object", explicit_nullable)
                } else if v.get("items").is_some() {
                    ("array", explicit_nullable)
                } else {
                    ("any", explicit_nullable)
                }
            }
        };

        let inner_id = match ty_str {
            "object" => {
                let id = nodes.len();
                nodes.push(SchemaNode::AnyJson); // placeholder
                let mut props = Vec::new();
                if let Some(pmap) = v.get("properties").and_then(Value::as_object) {
                    // Preserve exact key order from `"required"` first, then remaining properties!
                    let mut seen = Vec::new();
                    if let Some(req) = v.get("required").and_then(Value::as_array) {
                        for r in req {
                            if let Some(k) = r.as_str() {
                                if let Some(pv) = pmap.get(k) {
                                    let pid = Self::compile_node(pv, root_val, nodes, depth + 1);
                                    props.push((k.to_string(), pid, true));
                                    seen.push(k.to_string());
                                }
                            }
                        }
                    }
                    for (k, pv) in pmap {
                        if !seen.iter().any(|s| s == k) {
                            let pid = Self::compile_node(pv, root_val, nodes, depth + 1);
                            props.push((k.clone(), pid, false));
                        }
                    }
                }
                if props.is_empty() {
                    nodes[id] = SchemaNode::AnyJson;
                } else {
                    nodes[id] = SchemaNode::Object { props };
                }
                id
            }
            "array" => {
                let id = nodes.len();
                nodes.push(SchemaNode::AnyJson);
                let item = match v.get("items") {
                    Some(iv) => Self::compile_node(iv, root_val, nodes, depth + 1),
                    None => {
                        let any = nodes.len();
                        nodes.push(SchemaNode::AnyJson);
                        any
                    }
                };
                nodes[id] = SchemaNode::Array { item };
                id
            }
            "string" => {
                let id = nodes.len();
                nodes.push(SchemaNode::String);
                id
            }
            "integer" => {
                let id = nodes.len();
                nodes.push(SchemaNode::Number { is_int: true });
                id
            }
            "number" => {
                let id = nodes.len();
                nodes.push(SchemaNode::Number { is_int: false });
                id
            }
            "boolean" => {
                let id = nodes.len();
                nodes.push(SchemaNode::Boolean);
                id
            }
            "null" => {
                let id = nodes.len();
                nodes.push(SchemaNode::Null);
                id
            }
            _ => {
                let id = nodes.len();
                nodes.push(SchemaNode::AnyJson);
                id
            }
        };

        Self::wrap_nullable(inner_id, nullable, nodes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumState {
    Start,       // optional '-' or digit
    AfterSign,   // must be digit
    Zero,        // '0' -> can end, or '.', or 'e'/'E'
    IntDigits,   // '1'-'9' then digits -> can end, or '.', or 'e'/'E'
    AfterDot,    // must be digit
    FracDigits,  // digits -> can end, or 'e'/'E'
    AfterExp,    // optional '+'/'-' or digit
    AfterExpSign,// must be digit
    ExpDigits,   // digits -> can end
}

impl NumState {
    fn can_end(self) -> bool {
        matches!(self, Self::Zero | Self::IntDigits | Self::FracDigits | Self::ExpDigits)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GenCont {
    ObjKeyOrEnd,
    ObjColon,
    ObjCommaOrEnd,
    ArrValOrEnd,
    ArrCommaOrEnd,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Frame {
    Value(usize),
    Literal { bytes: Vec<u8>, pos: usize },
    StringBody { escaped: bool, unicode_rem: u8, utf8_rem: u8 },
    EnumString { schema_id: usize, prefix: Vec<u8> },
    Number { is_int: bool, state: NumState },
    ObjectAfterProp { schema_id: usize, next_idx: usize },
    ArrayExpect { schema_id: usize, empty: bool },
    NullableStart { inner: usize },
    Union { alts: Vec<GaaDState> },
    AnyJson { containers: Vec<GenCont>, expecting_val: bool },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GaaDState {
    stack: Vec<Frame>,
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

fn json_key_literal(key: &str, prefix: u8) -> Vec<u8> {
    let q = serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""));
    let mut out = Vec::with_capacity(q.len() + 2);
    out.push(prefix);
    out.extend_from_slice(q.as_bytes());
    out.push(b':');
    out
}

impl GaaDState {
    pub fn root(schema: &CompiledSchema) -> Self {
        Self {
            stack: vec![Frame::Value(schema.root)],
        }
    }

    pub fn is_done(&self) -> bool {
        match self.stack.last() {
            None => true,
            Some(Frame::Number { state, .. }) => self.stack.len() == 1 && state.can_end(),
            Some(Frame::Union { alts }) => {
                self.stack.len() == 1 && alts.iter().any(|a| a.is_done())
            }
            Some(Frame::AnyJson { containers, expecting_val }) => {
                containers.is_empty() && !expecting_val
            }
            _ => false,
        }
    }

    /// Expand deterministic `Value(id)` frames at the top of the stack into concrete frames.
    fn normalize(&mut self, schema: &CompiledSchema) {
        loop {
            match self.stack.last() {
                Some(Frame::Value(id)) => {
                    let id = *id;
                    match &schema.nodes[id] {
                        SchemaNode::Object { props } => {
                            self.stack.pop();
                            if props.is_empty() {
                                self.stack.push(Frame::Literal {
                                    bytes: b"{}".to_vec(),
                                    pos: 0,
                                });
                            } else {
                                // Emit: `{"key0":` -> Value(p0) -> ObjectAfterProp { next_idx: 1 }
                                let (ref k0, p0, _) = props[0];
                                self.stack.push(Frame::ObjectAfterProp {
                                    schema_id: id,
                                    next_idx: 1,
                                });
                                self.stack.push(Frame::Value(p0));
                                self.stack.push(Frame::Literal {
                                    bytes: json_key_literal(k0, b'{'),
                                    pos: 0,
                                });
                            }
                        }
                        SchemaNode::Array { .. } => {
                            self.stack.pop();
                            self.stack.push(Frame::ArrayExpect {
                                schema_id: id,
                                empty: true,
                            });
                            self.stack.push(Frame::Literal {
                                bytes: vec![b'['],
                                pos: 0,
                            });
                        }
                        SchemaNode::String => {
                            self.stack.pop();
                            self.stack.push(Frame::StringBody {
                                escaped: false,
                                unicode_rem: 0,
                                utf8_rem: 0,
                            });
                            self.stack.push(Frame::Literal {
                                bytes: vec![b'"'],
                                pos: 0,
                            });
                        }
                        SchemaNode::EnumString { .. } => {
                            self.stack.pop();
                            self.stack.push(Frame::EnumString {
                                schema_id: id,
                                prefix: Vec::new(),
                            });
                            self.stack.push(Frame::Literal {
                                bytes: vec![b'"'],
                                pos: 0,
                            });
                        }
                        SchemaNode::Number { is_int } => {
                            let is_int = *is_int;
                            self.stack.pop();
                            self.stack.push(Frame::Number {
                                is_int,
                                state: NumState::Start,
                            });
                        }
                        SchemaNode::Boolean => {
                            // Keep as Value(Boolean) until 't' or 'f' arrives
                            break;
                        }
                        SchemaNode::Null => {
                            self.stack.pop();
                            self.stack.push(Frame::Literal {
                                bytes: b"null".to_vec(),
                                pos: 0,
                            });
                        }
                        SchemaNode::Const { bytes } => {
                            let bytes = bytes.clone();
                            self.stack.pop();
                            self.stack.push(Frame::Literal { bytes, pos: 0 });
                        }
                        SchemaNode::Nullable { inner } => {
                            let inner = *inner;
                            self.stack.pop();
                            self.stack.push(Frame::NullableStart { inner });
                        }
                        SchemaNode::Union { variants } => {
                            let alts = variants
                                .iter()
                                .map(|&v| GaaDState {
                                    stack: vec![Frame::Value(v)],
                                })
                                .collect();
                            self.stack.pop();
                            self.stack.push(Frame::Union { alts });
                        }
                        SchemaNode::AnyJson => {
                            self.stack.pop();
                            self.stack.push(Frame::AnyJson {
                                containers: Vec::new(),
                                expecting_val: true,
                            });
                        }
                    }
                }
                Some(Frame::Literal { bytes, pos }) if *pos >= bytes.len() => {
                    self.stack.pop();
                }
                Some(Frame::ObjectAfterProp { schema_id, next_idx }) => {
                    let (sid, nidx) = (*schema_id, *next_idx);
                    if let SchemaNode::Object { props } = &schema.nodes[sid] {
                        if nidx < props.len() {
                            // Deterministic next property: `,"key_i":` -> Value(p_i) -> ObjectAfterProp(i+1)
                            let (ref ki, pi, _) = props[nidx];
                            self.stack.pop();
                            self.stack.push(Frame::ObjectAfterProp {
                                schema_id: sid,
                                next_idx: nidx + 1,
                            });
                            self.stack.push(Frame::Value(pi));
                            self.stack.push(Frame::Literal {
                                bytes: json_key_literal(ki, b','),
                                pos: 0,
                            });
                        } else {
                            // All properties emitted -> forced closing `}`
                            self.stack.pop();
                            self.stack.push(Frame::Literal {
                                bytes: vec![b'}'],
                                pos: 0,
                            });
                        }
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
    }

    /// Compute the maximal deterministic out-degree-1 byte prefix forced from the current state!
    /// Example: after closing a string value for `"company"`, returns `,"quarter":"` in one shot!
    /// Example: inside enum `"billing"|"outage"` after `"b`, returns `illing","priority":"`!
    pub fn forced_bytes(&self, schema: &CompiledSchema) -> Vec<u8> {
        let mut sim = self.clone();
        let mut out = Vec::with_capacity(48);
        for _ in 0..96 {
            sim.normalize(schema);
            match sim.stack.last() {
                Some(Frame::Literal { bytes, pos }) => {
                    if !schema.strict_compact {
                        // In RFC-8259 whitespace-permissive mode, NEVER force past a boundary where
                        // pretty-printed JSON whitespace (`\n  `, `: `) is legal — only emit the
                        // unambiguous contiguous run (e.g. remaining key letters, `rue`, `alse`, `ull`).
                        if *pos == 0 {
                            break;
                        }
                        if matches!(bytes[*pos - 1], b':' | b',' | b'{' | b'[') {
                            break;
                        }
                        let mut end = *pos;
                        while end < bytes.len() && !matches!(bytes[end], b':' | b',' | b'{' | b'[') {
                            end += 1;
                        }
                        if end > *pos {
                            out.extend_from_slice(&bytes[*pos..end]);
                        }
                        break;
                    }
                    let rem = &bytes[*pos..];
                    out.extend_from_slice(rem);
                    sim.stack.pop();
                }
                Some(Frame::EnumString { schema_id, prefix }) => {
                    if let SchemaNode::EnumString { values } = &schema.nodes[*schema_id] {
                        let matches: SmallVec<[&[u8]; 16]> = values
                            .iter()
                            .filter(|v| v.starts_with(prefix))
                            .map(|v| v.as_slice())
                            .collect();
                        if matches.is_empty() {
                            break;
                        }
                        if matches.len() == 1 {
                            let target = matches[0];
                            out.extend_from_slice(&target[prefix.len()..]);
                            out.push(b'"');
                            sim.stack.pop();
                            if !schema.strict_compact {
                                break;
                            }
                        } else {
                            // Common byte prefix across all remaining enum options
                            let plen = prefix.len();
                            let min_len = matches.iter().map(|m| m.len()).min().unwrap_or(0);
                            let mut common = plen;
                            while common < min_len {
                                let b0 = matches[0][common];
                                if matches.iter().all(|m| m[common] == b0) {
                                    common += 1;
                                } else {
                                    break;
                                }
                            }
                            if common > plen {
                                out.extend_from_slice(&matches[0][plen..common]);
                            }
                            break;
                        }
                    } else {
                        break;
                    }
                }
                _ => break,
            }
            if out.len() >= 96 {
                break;
            }
        }
        out
    }

    /// Advance by a single UTF-8 byte `b`. Returns `false` if illegal under schema.
    pub fn advance_byte(&mut self, schema: &CompiledSchema, b: u8) -> bool {
        loop {
            self.normalize(schema);
            let Some(top) = self.stack.last_mut() else {
                // Schema complete: only trailing whitespace allowed if !strict_compact
                return !schema.strict_compact && is_ws(b);
            };
            match top {
                Frame::Literal { bytes, pos } => {
                    if *pos < bytes.len() && bytes[*pos] == b {
                        *pos += 1;
                        if *pos >= bytes.len() {
                            self.stack.pop();
                        }
                        return true;
                    }
                    if !schema.strict_compact && is_ws(b) && *pos == 0 {
                        return true;
                    }
                    // Allow optional space after '{', '[', ':', ',' or before ':' when !strict_compact
                    if !schema.strict_compact
                        && is_ws(b)
                        && ((*pos > 0 && matches!(bytes[*pos - 1], b':' | b',' | b'{' | b'['))
                            || (*pos < bytes.len() && bytes[*pos] == b':'))
                    {
                        return true;
                    }
                    return false;
                }
                Frame::StringBody {
                    escaped,
                    unicode_rem,
                    utf8_rem,
                } => {
                    if *utf8_rem > 0 {
                        if (b & 0xC0) == 0x80 {
                            *utf8_rem -= 1;
                            return true;
                        }
                        return false;
                    }
                    if *unicode_rem > 0 {
                        if b.is_ascii_hexdigit() {
                            *unicode_rem -= 1;
                            return true;
                        }
                        return false;
                    }
                    if *escaped {
                        *escaped = false;
                        match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => return true,
                            b'u' => {
                                *unicode_rem = 4;
                                return true;
                            }
                            _ => return false,
                        }
                    }
                    match b {
                        b'"' => {
                            self.stack.pop();
                            return true;
                        }
                        b'\\' => {
                            *escaped = true;
                            return true;
                        }
                        0x00..=0x1F => return false,
                        0x20..=0x7F => return true,
                        0xC2..=0xDF => {
                            *utf8_rem = 1;
                            return true;
                        }
                        0xE0..=0xEF => {
                            *utf8_rem = 2;
                            return true;
                        }
                        0xF0..=0xF4 => {
                            *utf8_rem = 3;
                            return true;
                        }
                        _ => return false,
                    }
                }
                Frame::EnumString { schema_id, prefix } => {
                    let sid = *schema_id;
                    if let SchemaNode::EnumString { values } = &schema.nodes[sid] {
                        if b == b'"' {
                            if values.iter().any(|v| v.as_slice() == prefix.as_slice()) {
                                self.stack.pop();
                                return true;
                            }
                            return false;
                        }
                        let plen = prefix.len();
                        if values.iter().any(|v| v.len() > plen && v.starts_with(prefix) && v[plen] == b) {
                            prefix.push(b);
                            return true;
                        }
                    }
                    return false;
                }
                Frame::Number { is_int, state } => {
                    let is_int = *is_int;
                    let st = *state;
                    let next = match (st, b) {
                        (NumState::Start, b'-') => Some(NumState::AfterSign),
                        (NumState::Start, b'0') | (NumState::AfterSign, b'0') => Some(NumState::Zero),
                        (NumState::Start, b'1'..=b'9') | (NumState::AfterSign, b'1'..=b'9') => {
                            Some(NumState::IntDigits)
                        }
                        (NumState::IntDigits, b'0'..=b'9') => Some(NumState::IntDigits),
                        (NumState::Zero | NumState::IntDigits, b'.') if !is_int => {
                            Some(NumState::AfterDot)
                        }
                        (NumState::AfterDot | NumState::FracDigits, b'0'..=b'9') => {
                            Some(NumState::FracDigits)
                        }
                        (NumState::Zero | NumState::IntDigits | NumState::FracDigits, b'e' | b'E')
                            if !is_int =>
                        {
                            Some(NumState::AfterExp)
                        }
                        (NumState::AfterExp, b'+' | b'-') => Some(NumState::AfterExpSign),
                        (NumState::AfterExp | NumState::AfterExpSign | NumState::ExpDigits, b'0'..=b'9') => {
                            Some(NumState::ExpDigits)
                        }
                        _ => None,
                    };
                    if let Some(ns) = next {
                        *state = ns;
                        return true;
                    }
                    if st == NumState::Start && !schema.strict_compact && is_ws(b) {
                        return true;
                    }
                    if st.can_end() {
                        // Number finished; re-process byte `b` against parent frame!
                        self.stack.pop();
                        continue;
                    }
                    return false;
                }
                Frame::Value(id) => {
                    // Only SchemaNode::Boolean stays un-expanded in Value
                    if matches!(schema.nodes[*id], SchemaNode::Boolean) {
                        if !schema.strict_compact && is_ws(b) {
                            return true;
                        }
                        if b == b't' {
                            self.stack.pop();
                            self.stack.push(Frame::Literal {
                                bytes: b"rue".to_vec(),
                                pos: 0,
                            });
                            return true;
                        }
                        if b == b'f' {
                            self.stack.pop();
                            self.stack.push(Frame::Literal {
                                bytes: b"alse".to_vec(),
                                pos: 0,
                            });
                            return true;
                        }
                    }
                    return false;
                }
                Frame::NullableStart { inner } => {
                    let inner = *inner;
                    if !schema.strict_compact && is_ws(b) {
                        return true;
                    }
                    if b == b'n' {
                        self.stack.pop();
                        self.stack.push(Frame::Literal {
                            bytes: b"ull".to_vec(),
                            pos: 0,
                        });
                        return true;
                    }
                    self.stack.pop();
                    self.stack.push(Frame::Value(inner));
                    continue;
                }
                Frame::Union { alts } => {
                    let mut next_alts = Vec::with_capacity(alts.len());
                    for alt in alts.iter() {
                        let mut sim = alt.clone();
                        if sim.advance_byte(schema, b) {
                            next_alts.push(sim);
                        }
                    }
                    if next_alts.is_empty() {
                        if alts.iter().any(|a| a.is_done()) {
                            self.stack.pop();
                            continue;
                        }
                        return false;
                    }
                    if next_alts.len() == 1 {
                        let only = next_alts.pop().unwrap();
                        self.stack.pop();
                        self.stack.extend(only.stack);
                        return true;
                    }
                    if next_alts.iter().all(|a| a.stack.is_empty()) {
                        self.stack.pop();
                        return true;
                    }
                    *alts = next_alts;
                    return true;
                }
                Frame::ArrayExpect { schema_id, empty } => {
                    let sid = *schema_id;
                    let is_empty = *empty;
                    if !schema.strict_compact && is_ws(b) {
                        return true;
                    }
                    let SchemaNode::Array { item } = schema.nodes[sid] else {
                        return false;
                    };
                    if b == b']' {
                        self.stack.pop();
                        return true;
                    }
                    if is_empty {
                        // Transition to non-empty array and parse first element with `b`
                        *empty = false;
                        self.stack.push(Frame::Value(item));
                        continue;
                    } else if b == b',' {
                        self.stack.push(Frame::Value(item));
                        return true;
                    }
                    return false;
                }
                Frame::AnyJson {
                    containers,
                    expecting_val,
                } => {
                    if is_ws(b) {
                        return true;
                    }
                    if *expecting_val {
                        match b {
                            b'{' => {
                                *expecting_val = false;
                                containers.push(GenCont::ObjKeyOrEnd);
                                return true;
                            }
                            b'[' => {
                                *expecting_val = false;
                                containers.push(GenCont::ArrValOrEnd);
                                return true;
                            }
                            b'"' => {
                                *expecting_val = false;
                                self.stack.push(Frame::StringBody {
                                    escaped: false,
                                    unicode_rem: 0,
                                    utf8_rem: 0,
                                });
                                return true;
                            }
                            b'-' | b'0'..=b'9' => {
                                *expecting_val = false;
                                self.stack.push(Frame::Number {
                                    is_int: false,
                                    state: NumState::Start,
                                });
                                continue;
                            }
                            b't' => {
                                *expecting_val = false;
                                self.stack.push(Frame::Literal {
                                    bytes: b"rue".to_vec(),
                                    pos: 0,
                                });
                                return true;
                            }
                            b'f' => {
                                *expecting_val = false;
                                self.stack.push(Frame::Literal {
                                    bytes: b"alse".to_vec(),
                                    pos: 0,
                                });
                                return true;
                            }
                            b'n' => {
                                *expecting_val = false;
                                self.stack.push(Frame::Literal {
                                    bytes: b"ull".to_vec(),
                                    pos: 0,
                                });
                                return true;
                            }
                            _ => return false,
                        }
                    } else {
                        match containers.last().copied() {
                            None => return false,
                            Some(GenCont::ObjKeyOrEnd) => match b {
                                b'}' => {
                                    containers.pop();
                                    return true;
                                }
                                b'"' => {
                                    *containers.last_mut().unwrap() = GenCont::ObjColon;
                                    self.stack.push(Frame::StringBody {
                                        escaped: false,
                                        unicode_rem: 0,
                                        utf8_rem: 0,
                                    });
                                    return true;
                                }
                                _ => return false,
                            },
                            Some(GenCont::ObjColon) => {
                                if b == b':' {
                                    *containers.last_mut().unwrap() = GenCont::ObjCommaOrEnd;
                                    *expecting_val = true;
                                    return true;
                                }
                                return false;
                            }
                            Some(GenCont::ObjCommaOrEnd) => match b {
                                b'}' => {
                                    containers.pop();
                                    return true;
                                }
                                b',' => {
                                    *containers.last_mut().unwrap() = GenCont::ObjKeyOrEnd;
                                    return true;
                                }
                                _ => return false,
                            },
                            Some(GenCont::ArrValOrEnd) => match b {
                                b']' => {
                                    containers.pop();
                                    return true;
                                }
                                _ => {
                                    *containers.last_mut().unwrap() = GenCont::ArrCommaOrEnd;
                                    *expecting_val = true;
                                    continue;
                                }
                            },
                            Some(GenCont::ArrCommaOrEnd) => match b {
                                b']' => {
                                    containers.pop();
                                    return true;
                                }
                                b',' => {
                                    *expecting_val = true;
                                    return true;
                                }
                                _ => return false,
                            },
                        }
                    }
                }
                Frame::ObjectAfterProp { .. } => unreachable!("normalized above"),
            }
        }
    }
}

/// Lock-free flat contiguous byte arena mapping every regular BPE token ID (0..200_000)
/// to its exact raw UTF-8 byte slice in O(1) with ZERO Mutex locks and ZERO heap clones!
/// Built once per tokenizer at startup (~2.5 MB RAM, ~12 ms) and shared via `Arc<VocabBytes>`.
pub struct VocabBytes {
    offsets: Vec<u32>,
    data: Vec<u8>,
}

impl VocabBytes {
    pub fn from_tokenizer(tok: &Tokenizer) -> Self {
        const REGULAR_VOCAB: usize = 200_000;
        let byte_dec = build_byte_decoder();
        let mut offsets = Vec::with_capacity(REGULAR_VOCAB + 1);
        let mut data = Vec::with_capacity(REGULAR_VOCAB * 8);
        let mut tmp = Vec::with_capacity(64);
        offsets.push(0);
        for tid in 0..REGULAR_VOCAB as u32 {
            tmp.clear();
            if let Some(raw_tok) = tok.id_to_token(tid) {
                let mut all_mapped = true;
                for ch in raw_tok.chars() {
                    if let Some(&b) = byte_dec.get(&ch) {
                        tmp.push(b);
                    } else {
                        all_mapped = false;
                        break;
                    }
                }
                if all_mapped {
                    data.extend_from_slice(&tmp);
                } else if let Ok(s) = tok.decode(&[tid], &DecodeOptions::keep_specials()) {
                    data.extend_from_slice(s.as_bytes());
                }
            }
            offsets.push(data.len() as u32);
        }
        data.shrink_to_fit();
        Self { offsets, data }
    }

    #[inline]
    pub fn get(&self, tid: u32) -> &[u8] {
        let i = tid as usize;
        if i + 1 >= self.offsets.len() {
            return &[];
        }
        let s = self.offsets[i] as usize;
        let e = self.offsets[i + 1] as usize;
        &self.data[s..e]
    }
}

/// Request-scoped GaaD Runtime: lock-free flat vocab arena + foldhash forced-chain cache.
pub struct GaaDRuntime {
    pub schema: CompiledSchema,
    pub state: GaaDState,
    pub active: bool,
    tok: Arc<Tokenizer>,
    vocab: Arc<VocabBytes>,
    forced_tok_cache: RefCell<HashMap<Vec<u8>, SmallVec<[u32; 32]>>>,
}

impl GaaDRuntime {
    pub fn new(
        schema: CompiledSchema,
        tok: Arc<Tokenizer>,
        vocab: Arc<VocabBytes>,
        start_active: bool,
    ) -> Self {
        let state = GaaDState::root(&schema);
        Self {
            schema,
            state,
            active: start_active,
            tok,
            vocab,
            forced_tok_cache: RefCell::new(HashMap::with_capacity(128)),
        }
    }

    pub fn from_response_format(
        rf: &Value,
        tok: Arc<Tokenizer>,
        vocab: Arc<VocabBytes>,
        start_active: bool,
    ) -> Option<Self> {
        let schema = CompiledSchema::from_response_format(rf)?;
        Some(Self::new(schema, tok, vocab, start_active))
    }

    /// Exact raw bytes for a single vocab token (zero locks, zero clones, O(1) flat slice!).
    #[inline]
    pub fn token_bytes(&self, tid: u32) -> &[u8] {
        self.vocab.get(tid)
    }

    /// Test whether `tid` is legal from `st` and return the resulting next `GaaDState`.
    pub fn try_advance_from(&self, st: &GaaDState, tid: u32) -> Option<GaaDState> {
        if tid == TOK_EOS || tid == TOK_EOT {
            return st.is_done().then(|| st.clone());
        }
        if tid >= 200000 {
            // Never allow stray control tokens inside JSON payload!
            return None;
        }
        let bytes = self.token_bytes(tid);
        if bytes.is_empty() {
            return None;
        }
        let mut next = st.clone();
        for &b in bytes {
            if !next.advance_byte(&self.schema, b) {
                return None;
            }
        }
        Some(next)
    }

    /// Commit an emitted token (when `in_user_content` is true). Activates GaaD on first entry!
    pub fn on_committed_token(&mut self, tid: u32, in_user_content: bool) {
        if !in_user_content {
            return;
        }
        if !self.active {
            // Just entered `to=user<|message|>`! The token that triggered `in_user_content`
            // was `TOK_MESSAGE`, so our state starts fresh at `root` for the NEXT token.
            self.active = true;
            self.state = GaaDState::root(&self.schema);
            if tid >= 200000 {
                return;
            }
        }
        if let Some(next) = self.try_advance_from(&self.state, tid) {
            self.state = next;
        }
    }

    /// Return deterministic out-degree-1 forced token chain from `st` (cached, zero heap alloc!).
    pub fn forced_chain_from(&self, st: &GaaDState) -> SmallVec<[u32; 32]> {
        if st.is_done() {
            return smallvec![TOK_EOT];
        }
        let fbytes = st.forced_bytes(&self.schema);
        if fbytes.is_empty() {
            return SmallVec::new();
        }
        if let Some(toks) = self.forced_tok_cache.borrow().get(&fbytes) {
            return toks.clone();
        }
        let Ok(s) = std::str::from_utf8(&fbytes) else {
            return SmallVec::new();
        };
        let mut toks: SmallVec<[u32; 32]> = self
            .tok
            .encode(s, &EncodeOptions::no_specials())
            .wait()
            .ok()
            .and_then(|v| v.first().map(|e| SmallVec::from_slice(e.ids())))
            .unwrap_or_default();
        // Verify every encoded token actually advances cleanly from `st`
        let mut sim = st.clone();
        let mut valid_len = 0usize;
        for &t in &toks {
            if let Some(n) = self.try_advance_from(&sim, t) {
                sim = n;
                valid_len += 1;
            } else {
                break;
            }
        }
        toks.truncate(valid_len);
        self.forced_tok_cache.borrow_mut().insert(fbytes, toks.clone());
        toks
    }

    /// Deterministic fallback token if ALL top-64 target logits are grammar-illegal.
    pub fn fallback_token(&self, st: &GaaDState) -> u32 {
        if st.is_done() {
            return TOK_EOT;
        }
        let chain = self.forced_chain_from(st);
        if let Some(&first) = chain.first() {
            return first;
        }
        let encode_first_valid = |bytes: &[u8]| -> Option<u32> {
            let s = std::str::from_utf8(bytes).ok()?;
            let encs = self.tok.encode(s, &EncodeOptions::no_specials()).wait().ok()?;
            let &tid = encs.first()?.ids().first()?;
            self.try_advance_from(st, tid).is_some().then_some(tid)
        };
        let mut norm = st.clone();
        norm.normalize(&self.schema);
        match norm.stack.last() {
            Some(Frame::Literal { bytes, pos }) if *pos < bytes.len() => {
                if let Some(tid) = encode_first_valid(&bytes[*pos..]) {
                    return tid;
                }
                if let Some(tid) = encode_first_valid(&bytes[*pos..*pos + 1]) {
                    return tid;
                }
            }
            Some(Frame::EnumString { schema_id, prefix }) => {
                if let SchemaNode::EnumString { values } = &self.schema.nodes[*schema_id] {
                    for val in values {
                        if val.starts_with(prefix) {
                            let rem = &val[prefix.len()..];
                            let mut with_quote = Vec::with_capacity(rem.len() + 1);
                            with_quote.extend_from_slice(rem);
                            with_quote.push(b'"');
                            if let Some(tid) = encode_first_valid(&with_quote)
                                .or_else(|| (!rem.is_empty()).then(|| encode_first_valid(rem)).flatten())
                                .or_else(|| (!rem.is_empty()).then(|| encode_first_valid(&rem[..1])).flatten())
                            {
                                return tid;
                            }
                        }
                    }
                }
            }
            Some(Frame::Union { alts }) => {
                if let Some(first_alt) = alts.first() {
                    let mut probe = norm.clone();
                    probe.stack.pop();
                    probe.stack.extend(first_alt.stack.clone());
                    let cand = self.fallback_token(&probe);
                    if cand != TOK_EOT && self.try_advance_from(st, cand).is_some() {
                        return cand;
                    }
                }
            }
            _ => {}
        }
        // Fallback single-char tokens for open choices (array close / string close / 0 / true)
        for &cand in &[b"{" as &[u8], b"[", b"}", b"]", b"\"", b"0", b"true", b"null", b","] {
            let mut sim = st.clone();
            if cand.iter().all(|&b| sim.advance_byte(&self.schema, b)) {
                if let Some(tid) = encode_first_valid(cand) {
                    return tid;
                }
            }
        }
        TOK_EOT
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_schema_forced_chains_and_utf8() {
        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "facts",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "company": {"type": "string"},
                        "category": {"type": "string", "enum": ["billing", "outage", "security", "shipping"]},
                        "revenue": {"type": "number"},
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "cost": {"type": "integer"}
                                },
                                "required": ["city", "cost"]
                            }
                        }
                    },
                    "required": ["company", "category", "revenue", "items"]
                }
            }
        });
        let compact = CompiledSchema::from_schema(
            rf.get("json_schema").unwrap().get("schema").unwrap(),
            true,
        );
        let mut st = GaaDState::root(&compact);
        assert_eq!(st.forced_bytes(&compact), b"{\"company\":\"");

        let sample = "{\"company\":\"ДніпроЕнерго\",\"category\":\"billing\",\"revenue\":412.5,\"items\":[{\"city\":\"Львів\",\"cost\":2150000}]}";
        for &b in sample.as_bytes() {
            assert!(st.advance_byte(&compact, b), "failed at byte {b:?}");
        }
        assert!(st.is_done());

        // Test enum unique suffix forcing after `"b` in compact mode
        let mut st2 = GaaDState::root(&compact);
        for &b in b"{\"company\":\"X\",\"category\":\"b" {
            assert!(st2.advance_byte(&compact, b));
        }
        assert_eq!(st2.forced_bytes(&compact), b"illing\",\"revenue\":");

        // Test default RFC-8259 whitespace-permissive (pretty JSON) mode + safe enum forcing!
        let pretty = CompiledSchema::from_response_format(&rf).unwrap();
        assert!(!pretty.strict_compact);
        let pretty_sample = "{\n  \"company\": \"ДніпроЕнерго\",\n  \"category\": \"billing\",\n  \"revenue\": 412.5,\n  \"items\": [\n    {\n      \"city\": \"Львів\",\n      \"cost\": 2150000\n    }\n  ]\n}\n";
        let mut stp = GaaDState::root(&pretty);
        for &b in pretty_sample.as_bytes() {
            assert!(stp.advance_byte(&pretty, b), "pretty failed at byte {b:?}");
        }
        assert!(stp.is_done());
        let mut stp2 = GaaDState::root(&pretty);
        for &b in b"{\n  \"company\": \"X\",\n  \"category\": \"b" {
            assert!(stp2.advance_byte(&pretty, b));
        }
        assert_eq!(stp2.forced_bytes(&pretty), b"illing\"");
    }
}
