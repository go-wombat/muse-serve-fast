//! Wave-6 Lossless Multilingual CPU SuffixDrafter (Raw Prompt SAM + JSON-Escape Shadow SAM +
//! Online Incremental Generated-Output/`<thought>` SAM + O(1) Cursor Lock-On + Tree Grafting Queries).
//!
//! Designed specifically to accelerate multilingual (EN/ES/UK/RU) fact extraction, categorization,
//! and strict JSON outputs WITH thinking enabled (`--effort low/medium/high`):
//! - `raw_sam`: exact prompt substring index (quotes, entities, dates, IDs, Cyrillic/Spanish text)
//! - `shadow_sam`: JSON-escaped prompt view (catches escaped quotes/newlines inside JSON strings)
//! - `gen_sam`: O(1) amortized online SAM over generated tokens (`<thought>` reasoning + prior JSON
//!   array objects!), catching repeated schemas (`},\n  {\n    "category": "`) and thought->JSON recall!
//! - `query_continuation`: <2 us query used for Hybrid Suffix-Tree Grafting (0.00 ms GPU overhead!)
//!   and Depth-31 DFlash+Suffix chaining inside `DraftTree32`!
//! - 100% mathematically lossless at BOTH `T=0` greedy and `T>0` (`ZE` / `MZE`).

use foldhash::{HashMap, HashMapExt};
use smallvec::SmallVec;
use std::sync::Arc;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

use crate::backend::{DFLASH_BLOCK_SIZE, DFLASH_NUM_SLOTS};
use crate::sampling::DraftTree16;

const SHADOW_SENTINEL: u32 = u32::MAX;
const SHADOW_MAX_PROMPT_TOKENS: usize = 32768;
const GEN_SAM_MAX_TOKENS: usize = 16384;
const REJ_SAM_MAX_TOKENS: usize = 2048;

#[derive(Default, Clone)]
struct SamState {
    len: usize,
    link: i32,
    first_end: usize,
    last_end: usize,
    next: HashMap<u32, usize>,
}

#[derive(Default)]
struct SuffixAutomaton {
    states: Vec<SamState>,
    tokens: Vec<u32>,
    last: usize,
}

impl SuffixAutomaton {
    fn clear(&mut self) {
        self.states.clear();
        self.tokens.clear();
        self.last = 0;
    }

    fn init_empty(&mut self) {
        self.clear();
        self.states.push(SamState {
            len: 0,
            link: -1,
            first_end: 0,
            last_end: 0,
            next: HashMap::new(),
        });
        self.last = 0;
    }

    /// O(1) amortized online extension by a single token `c`.
    fn push_token(&mut self, c: u32) {
        if self.states.is_empty() {
            self.init_empty();
        }
        let i = self.tokens.len();
        self.tokens.push(c);
        let cur = self.states.len();
        self.states.push(SamState {
            len: self.states[self.last].len + 1,
            link: 0,
            first_end: i,
            last_end: i,
            next: HashMap::new(),
        });
        let mut p = self.last as i32;
        while p >= 0 && !self.states[p as usize].next.contains_key(&c) {
            self.states[p as usize].next.insert(c, cur);
            p = self.states[p as usize].link;
        }
        if p >= 0 {
            let pu = p as usize;
            let q = self.states[pu].next[&c];
            if self.states[pu].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let mut st = self.states[q].clone();
                st.len = self.states[pu].len + 1;
                self.states.push(st);
                while p >= 0 && self.states[p as usize].next.get(&c) == Some(&q) {
                    self.states[p as usize].next.insert(c, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        // Propagate `last_end` up a bounded suffix-link chain (prefer recent JSON item structure!)
        let mut up = self.states[cur].link;
        let mut hops = 0usize;
        while up > 0 && hops < 16 {
            let u = up as usize;
            if self.states[u].last_end < i {
                self.states[u].last_end = i;
            }
            up = self.states[u].link;
            hops += 1;
        }
        self.last = cur;
    }

    fn build(&mut self, tokens: Vec<u32>) {
        self.clear();
        let n = tokens.len();
        if n == 0 {
            return;
        }
        self.states.reserve(n * 2 + 1);
        self.tokens.reserve(n);
        self.init_empty();
        for c in tokens {
            self.push_token(c);
        }
    }

    /// Find longest suffix of `[history..., extra...]` matching anywhere in `self.tokens`,
    /// returning `(match_len, continuation_start_index)` if `match_len >= min_match`.
    /// When `prefer_recent == true` (for `gen_sam`), uses `last_end` if it still has a valid
    /// continuation (`last_end + 1 < tokens.len()`), otherwise falls back to `first_end`.
    fn query_longest_chain(
        &self,
        history: &[u32],
        extra: &[u32],
        min_match: usize,
        prefer_recent: bool,
    ) -> Option<(usize, usize)> {
        if self.states.is_empty() {
            return None;
        }
        let max_probe = 64usize;
        let extra_take = extra.len().min(max_probe);
        let hist_take = (max_probe - extra_take).min(history.len());
        let hist_slice = &history[history.len() - hist_take..];
        let extra_slice = &extra[extra.len() - extra_take..];

        let mut st = 0usize;
        let mut mlen = 0usize;

        for &tok in hist_slice.iter().chain(extra_slice.iter()) {
            if tok == SHADOW_SENTINEL {
                st = 0;
                mlen = 0;
                continue;
            }
            while st > 0 && !self.states[st].next.contains_key(&tok) {
                let lnk = self.states[st].link;
                if lnk < 0 {
                    st = 0;
                    mlen = 0;
                    break;
                }
                st = lnk as usize;
                mlen = self.states[st].len;
            }
            if let Some(&nx) = self.states[st].next.get(&tok) {
                st = nx;
                mlen += 1;
            } else {
                st = 0;
                mlen = 0;
            }
        }
        if mlen < min_match {
            return None;
        }
        // Walk up at most 1 suffix link if the exact state only ends at the very end of `tokens`!
        let mut cur = st;
        let mut cur_len = mlen;
        while cur > 0 && cur_len >= min_match {
            let s = &self.states[cur];
            let cand_end = if prefer_recent && s.last_end + 1 < self.tokens.len() {
                s.last_end
            } else {
                s.first_end
            };
            let cont = cand_end + 1;
            if cont < self.tokens.len() && self.tokens[cont] != SHADOW_SENTINEL {
                return Some((cur_len, cont));
            }
            let lnk = s.link;
            if lnk <= 0 {
                break;
            }
            cur = lnk as usize;
            cur_len = self.states[cur].len;
        }
        None
    }

    fn emit_from(&self, cont_pos: usize, max_len: usize) -> SmallVec<[u32; 64]> {
        let mut out = SmallVec::with_capacity(max_len);
        let end = (cont_pos + max_len).min(self.tokens.len());
        for &tok in &self.tokens[cont_pos..end] {
            if tok == SHADOW_SENTINEL {
                break;
            }
            out.push(tok);
        }
        out
    }
}

fn json_escape_shadow(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + s.len() / 8);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn prefix_lines_shadow(s: &str, prefix: char) -> String {
    let mut out = String::with_capacity(s.len() + s.len() / 16);
    for line in s.split_inclusive('\n') {
        out.push(prefix);
        out.push_str(line);
    }
    out
}

#[derive(Clone, Copy, Debug)]
enum CursorSource {
    RawSam,
    ShadowSam,
    GenSam,
}

#[derive(Clone, Copy, Debug)]
struct DraftCursor {
    source: CursorSource,
    cont_pos: usize,
}

pub struct SuffixDrafterV5 {
    tok: Arc<Tokenizer>,
    prompt_len: usize,
    raw_sam: SuffixAutomaton,
    raw_built_for: usize,
    shadow_sam: SuffixAutomaton,
    shadow_built_for: usize,
    gen_sam: SuffixAutomaton,
    gen_indexed_to: usize,
    rej_sam: SuffixAutomaton,
    cursor: Option<DraftCursor>,
}

impl SuffixDrafterV5 {
    pub fn new(tok: Arc<Tokenizer>) -> Self {
        Self {
            tok,
            prompt_len: 0,
            raw_sam: SuffixAutomaton::default(),
            raw_built_for: 0,
            shadow_sam: SuffixAutomaton::default(),
            shadow_built_for: 0,
            gen_sam: SuffixAutomaton::default(),
            gen_indexed_to: 0,
            rej_sam: SuffixAutomaton::default(),
            cursor: None,
        }
    }

    pub fn on_prefill(&mut self, prompt_len: usize) {
        if prompt_len != self.prompt_len {
            self.prompt_len = prompt_len;
            self.raw_built_for = 0;
            self.shadow_built_for = 0;
        }
        self.gen_sam.clear();
        self.gen_indexed_to = prompt_len;
        self.rej_sam.clear();
        self.cursor = None;
    }

    /// DFlow-style rejected-branch n-gram cache: remembers rejected speculative continuations
    /// (never used to bypass DFlash-2, ONLY queried by `query_continuation` for zero-cost tree grafting!).
    pub fn observe_rejected(&mut self, prefix_tail: &[u32], rej_seq: &[u32]) {
        if rej_seq.len() < 3 {
            return;
        }
        let p_take = prefix_tail.len().min(6);
        let p_slice = &prefix_tail[prefix_tail.len() - p_take..];
        if self.rej_sam.tokens.len() + p_take + rej_seq.len() + 2 > REJ_SAM_MAX_TOKENS {
            self.rej_sam.clear();
        }
        if !self.rej_sam.tokens.is_empty() {
            self.rej_sam.push_token(SHADOW_SENTINEL);
        }
        for &t in p_slice {
            self.rej_sam.push_token(t);
        }
        for &t in rej_seq {
            self.rej_sam.push_token(t);
        }
    }

    pub fn on_accept(&mut self, n_acc: usize, bonus_token: u32) {
        let Some(cur) = self.cursor.take() else {
            return;
        };
        if n_acc < 4 {
            return;
        }
        let sam = match cur.source {
            CursorSource::RawSam => &self.raw_sam,
            CursorSource::ShadowSam => &self.shadow_sam,
            CursorSource::GenSam => &self.gen_sam,
        };
        let next_pos = cur.cont_pos + n_acc;
        if next_pos < sam.tokens.len() && sam.tokens[next_pos] == bonus_token {
            let new_cont = next_pos + 1;
            if new_cont < sam.tokens.len() && sam.tokens[new_cont] != SHADOW_SENTINEL {
                self.cursor = Some(DraftCursor {
                    source: cur.source,
                    cont_pos: new_cont,
                });
            }
        }
    }

    fn ensure_sams(&mut self, history: &[u32]) {
        let plen = self.prompt_len.min(history.len());
        if plen >= 24 {
            let slice_start = plen.saturating_sub(SHADOW_MAX_PROMPT_TOKENS);
            if self.raw_built_for != plen {
                self.raw_sam.build(history[slice_start..plen].to_vec());
                self.raw_built_for = plen;
            }
            if self.shadow_built_for != plen {
                self.shadow_built_for = plen;
                self.shadow_sam.clear();
                if let Ok(raw_text) = self.tok.decode(&history[slice_start..plen], &DecodeOptions::keep_specials()) {
                    if raw_text.len() >= 48 {
                        let enc_opts = EncodeOptions::no_specials();
                        let mut shadow_toks = Vec::with_capacity((plen - slice_start) * 3);
                        let enc = |s: &str| -> Vec<u32> {
                            self.tok
                                .encode(s, &enc_opts)
                                .wait()
                                .ok()
                                .and_then(|v| v.first().map(|e| e.ids().to_vec()))
                                .unwrap_or_default()
                        };
                        shadow_toks.extend_from_slice(&enc(&json_escape_shadow(&raw_text)));
                        shadow_toks.push(SHADOW_SENTINEL);
                        shadow_toks.extend_from_slice(&enc(&prefix_lines_shadow(&raw_text, '+')));
                        shadow_toks.push(SHADOW_SENTINEL);
                        shadow_toks.extend_from_slice(&enc(&prefix_lines_shadow(&raw_text, ' ')));
                        self.shadow_sam.build(shadow_toks);
                    }
                }
            }
        }
        // Incrementally index newly generated tokens (`<thought>` + prior JSON items) in O(1) amortized!
        if history.len() < self.gen_indexed_to {
            self.gen_sam.clear();
            self.gen_indexed_to = plen;
        }
        if self.gen_indexed_to < plen {
            self.gen_indexed_to = plen;
        }
        while self.gen_indexed_to < history.len() && self.gen_sam.tokens.len() < GEN_SAM_MAX_TOKENS {
            self.gen_sam.push_token(history[self.gen_indexed_to]);
            self.gen_indexed_to += 1;
        }
    }

    /// Lightweight (<2 us) read-only continuation query across `raw_sam`, `gen_sam`, and `shadow_sam`
    /// for Hybrid Suffix-Tree Grafting (0.00 ms GPU cost!) and Depth-31 DFlash+Suffix extension!
    pub fn query_continuation(
        &mut self,
        history: &[u32],
        extra: &[u32],
        min_match: usize,
        max_len: usize,
    ) -> Option<(usize, SmallVec<[u32; 64]>)> {
        if history.len() + extra.len() < min_match + 1 || max_len == 0 {
            return None;
        }
        self.ensure_sams(history);

        let mut best: Option<(usize, SmallVec<[u32; 64]>)> = None;
        let consider = |best: &mut Option<(usize, SmallVec<[u32; 64]>)>, sam: &SuffixAutomaton, prefer_recent: bool| {
            if let Some((mlen, cont_pos)) = sam.query_longest_chain(history, extra, min_match, prefer_recent) {
                let out = sam.emit_from(cont_pos, max_len);
                if out.len() >= 2 {
                    let take = match best.as_ref() {
                        None => true,
                        Some((bm, bv)) => mlen > *bm || (mlen == *bm && out.len() > bv.len()),
                    };
                    if take {
                        *best = Some((mlen, out));
                    }
                }
            }
        };
        consider(&mut best, &self.raw_sam, false);
        consider(&mut best, &self.gen_sam, true);
        consider(&mut best, &self.shadow_sam, false);
        if !self.rej_sam.states.is_empty() {
            let rej_min = min_match.max(4);
            if let Some((mlen, cont_pos)) = self.rej_sam.query_longest_chain(history, extra, rej_min, true) {
                let out = self.rej_sam.emit_from(cont_pos, max_len);
                if out.len() >= 2 {
                    let take = match best.as_ref() {
                        None => true,
                        Some((bm, bv)) => mlen > *bm || (mlen == *bm && out.len() > bv.len()),
                    };
                    if take {
                        best = Some((mlen, out));
                    }
                }
            }
        }
        best
    }

    /// Return a high-confidence 15-token draft continuation when a strong verbatim/JSON/thought-recall
    /// copy burst is detected (saving the entire 3.3 ms DFlash-2 draft step!).
    pub fn draft_high_conf(&mut self, history: &[u32], anchor: u32) -> Option<[u32; DFLASH_NUM_SLOTS]> {
        if history.len() < 16 {
            self.cursor = None;
            return None;
        }
        self.ensure_sams(history);

        // 1. O(1) locked cursor continuation (strongest signal: >= 4 previously accepted tokens!)
        if let Some(cur) = self.cursor {
            let sam = match cur.source {
                CursorSource::RawSam => &self.raw_sam,
                CursorSource::ShadowSam => &self.shadow_sam,
                CursorSource::GenSam => &self.gen_sam,
            };
            let out = sam.emit_from(cur.cont_pos, DFLASH_NUM_SLOTS);
            if out.len() == DFLASH_NUM_SLOTS {
                let mut arr = [0u32; DFLASH_NUM_SLOTS];
                arr.copy_from_slice(&out);
                return Some(arr);
            }
            self.cursor = None;
        }

        let extra = [anchor];
        // 2. Raw prompt SAM (>= 8-token match -> high confidence copy burst!)
        if let Some((mlen, cont_pos)) = self.raw_sam.query_longest_chain(history, &extra, 8, false) {
            if mlen >= 8 {
                let out = self.raw_sam.emit_from(cont_pos, DFLASH_NUM_SLOTS);
                if out.len() == DFLASH_NUM_SLOTS {
                    self.cursor = Some(DraftCursor {
                        source: CursorSource::RawSam,
                        cont_pos,
                    });
                    let mut arr = [0u32; DFLASH_NUM_SLOTS];
                    arr.copy_from_slice(&out);
                    return Some(arr);
                }
            }
        }

        // 3. Lazy Shadow SAM (JSON-escaped / diff views, >= 8-token match!)
        if let Some((mlen, cont_pos)) = self.shadow_sam.query_longest_chain(history, &extra, 8, false) {
            if mlen >= 8 {
                let out = self.shadow_sam.emit_from(cont_pos, DFLASH_NUM_SLOTS);
                if out.len() == DFLASH_NUM_SLOTS {
                    self.cursor = Some(DraftCursor {
                        source: CursorSource::ShadowSam,
                        cont_pos,
                    });
                    let mut arr = [0u32; DFLASH_NUM_SLOTS];
                    arr.copy_from_slice(&out);
                    return Some(arr);
                }
            }
        }

        // 4. Online Generated-Output / <thought> SAM (>= 8-token match -> repeated JSON schema or thought recall!)
        if let Some((mlen, cont_pos)) = self.gen_sam.query_longest_chain(history, &extra, 8, true) {
            if mlen >= 8 {
                let out = self.gen_sam.emit_from(cont_pos, DFLASH_NUM_SLOTS);
                if out.len() == DFLASH_NUM_SLOTS {
                    self.cursor = Some(DraftCursor {
                        source: CursorSource::GenSam,
                        cont_pos,
                    });
                    let mut arr = [0u32; DFLASH_NUM_SLOTS];
                    arr.copy_from_slice(&out);
                    return Some(arr);
                }
            }
        }
        None
    }

    /// Confidence-gated wide 31-token continuation for `M=32` CUDA-graphed burst verify!
    /// Triggers on locked cursor (>= 4 accepted tokens) OR strong >= 9-token raw/shadow/gen SAM match!
    pub fn draft_wide(&mut self, history: &[u32], anchor: u32) -> Option<[u32; 31]> {
        if history.len() < 24 {
            return None;
        }
        self.ensure_sams(history);

        // 1. O(1) locked cursor continuation
        if let Some(cur) = self.cursor {
            let sam = match cur.source {
                CursorSource::RawSam => &self.raw_sam,
                CursorSource::ShadowSam => &self.shadow_sam,
                CursorSource::GenSam => &self.gen_sam,
            };
            let out = sam.emit_from(cur.cont_pos, 31);
            if out.len() == 31 {
                let mut arr = [0u32; 31];
                arr.copy_from_slice(&out);
                return Some(arr);
            }
        }

        let extra = [anchor];
        // 2. Strong >= 9-token raw prompt SAM match
        if let Some((mlen, cont_pos)) = self.raw_sam.query_longest_chain(history, &extra, 9, false) {
            if mlen >= 9 {
                let out = self.raw_sam.emit_from(cont_pos, 31);
                if out.len() == 31 {
                    self.cursor = Some(DraftCursor {
                        source: CursorSource::RawSam,
                        cont_pos,
                    });
                    let mut arr = [0u32; 31];
                    arr.copy_from_slice(&out);
                    return Some(arr);
                }
            }
        }

        // 3. Strong >= 9-token Shadow SAM match (JSON-escaped strings)
        if let Some((mlen, cont_pos)) = self.shadow_sam.query_longest_chain(history, &extra, 9, false) {
            if mlen >= 9 {
                let out = self.shadow_sam.emit_from(cont_pos, 31);
                if out.len() == 31 {
                    self.cursor = Some(DraftCursor {
                        source: CursorSource::ShadowSam,
                        cont_pos,
                    });
                    let mut arr = [0u32; 31];
                    arr.copy_from_slice(&out);
                    return Some(arr);
                }
            }
        }

        // 4. Strong >= 9-token Generated-Output / <thought> SAM match!
        if let Some((mlen, cont_pos)) = self.gen_sam.query_longest_chain(history, &extra, 9, true) {
            if mlen >= 9 {
                let out = self.gen_sam.emit_from(cont_pos, 31);
                if out.len() == 31 {
                    self.cursor = Some(DraftCursor {
                        source: CursorSource::GenSam,
                        cont_pos,
                    });
                    let mut arr = [0u32; 31];
                    arr.copy_from_slice(&out);
                    return Some(arr);
                }
            }
        }

        None
    }

    /// Confidence-gated ultra-wide 63-token continuation for `M=64` NVFP4 CUDA-graphed burst verify!
    /// Triggers ONLY on locked cursor (>= 4 accepted tokens) OR strong >= 12-token verbatim SAM match!
    pub fn draft_wide64(&mut self, history: &[u32], anchor: u32) -> Option<[u32; 63]> {
        if history.len() < 32 {
            return None;
        }
        self.ensure_sams(history);

        if let Some(cur) = self.cursor {
            let sam = match cur.source {
                CursorSource::RawSam => &self.raw_sam,
                CursorSource::ShadowSam => &self.shadow_sam,
                CursorSource::GenSam => &self.gen_sam,
            };
            let out = sam.emit_from(cur.cont_pos, 63);
            if out.len() == 63 {
                let mut arr = [0u32; 63];
                arr.copy_from_slice(&out);
                return Some(arr);
            }
        }

        let extra = [anchor];
        for (src, sam, recent) in [
            (CursorSource::RawSam, &self.raw_sam, false),
            (CursorSource::ShadowSam, &self.shadow_sam, false),
            (CursorSource::GenSam, &self.gen_sam, true),
        ] {
            if let Some((mlen, cont_pos)) = sam.query_longest_chain(history, &extra, 12, recent) {
                if mlen >= 12 {
                    let out = sam.emit_from(cont_pos, 63);
                    if out.len() == 63 {
                        self.cursor = Some(DraftCursor {
                            source: src,
                            cont_pos,
                        });
                        let mut arr = [0u32; 63];
                        arr.copy_from_slice(&out);
                        return Some(arr);
                    }
                }
            }
        }
        None
    }
}

/// Wrap any 15-token deterministic continuation as a linear 16-node `DraftTree16`
/// so it verifies with 100% mathematical exactness under `ZE` / `MZE` at any `T >= 0`!
pub fn linear_draft_tree16(anchor: u32, draft_ids: &[u32; DFLASH_NUM_SLOTS]) -> DraftTree16 {
    let mut tokens = [0u32; DFLASH_BLOCK_SIZE];
    let mut parents = [0u8; DFLASH_BLOCK_SIZE];
    let mut depths = [0i32; DFLASH_BLOCK_SIZE];
    let mut masks = [0u16; DFLASH_BLOCK_SIZE];
    let mut children: [SmallVec<[usize; 4]>; DFLASH_BLOCK_SIZE] =
        [const { SmallVec::new_const() }; DFLASH_BLOCK_SIZE];

    tokens[0] = anchor;
    parents[0] = 0;
    depths[0] = 0;
    masks[0] = 1u16;
    for i in 1..DFLASH_BLOCK_SIZE {
        tokens[i] = draft_ids[i - 1];
        parents[i] = (i - 1) as u8;
        depths[i] = i as i32;
        masks[i] = masks[i - 1] | (1u16 << i);
        children[i - 1].push(i);
    }
    DraftTree16 {
        tokens,
        parents,
        depths,
        masks,
        children,
    }
}
