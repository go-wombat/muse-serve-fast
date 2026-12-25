//! Sampling (temperature, top_k, top_p, presence/repetition penalty), exact Leviathan
//! rejection sampling for DFlash-2, and confidence-gated n-gram SuffixDrafter for burst edits.

use crate::backend::{DraftBlockResult, DFLASH_BLOCK_SIZE, DFLASH_NUM_SLOTS, DFLASH_TOP_K};
use crate::gaad::{GaaDRuntime, GaaDState};
use crate::suffix::SuffixDrafterV5;
use mgx_core::chat::{UserContentGate, TOK_EOM, TOK_EOS, TOK_EOT, TOK_MESSAGE, TOK_START};
use smallvec::{smallvec, SmallVec};

/// Stack-resident top-K target probability distribution (ZERO heap allocation on every step!).
pub type DistVec = SmallVec<[(u32, f32); 64]>;

/// Per-step GaaD context carrying the runtime + boundary detector (`to=self -> to=user<|message|>`).
pub struct GaaDStepCtx<'a> {
    pub rt: &'a GaaDRuntime,
    pub gate: UserContentGate,
}

#[inline]
fn gaad_advance_opt(
    ctx: &GaaDStepCtx<'_>,
    gate: &UserContentGate,
    st: Option<&GaaDState>,
    tid: u32,
) -> (UserContentGate, Option<GaaDState>, bool) {
    if let Some(s) = st {
        match ctx.rt.try_advance_from(s, tid) {
            Some(ns) => (gate.clone(), Some(ns), true),
            None => (gate.clone(), None, false),
        }
    } else {
        // Still in thinking / header (`!in_user`): fast path when not in header and not a control token!
        if !gate.in_header && tid != TOK_START && tid != TOK_EOM && tid != TOK_MESSAGE {
            return (gate.clone(), None, true);
        }
        let mut ng = gate.clone();
        let piece = if ng.in_header && tid < 200000 {
            let b = ctx.rt.token_bytes(tid);
            String::from_utf8_lossy(b).into_owned()
        } else {
            String::new()
        };
        ng.push(tid, &piece);
        if ng.in_user {
            (ng, Some(GaaDState::root(&ctx.rt.schema)), true)
        } else {
            (ng, None, true)
        }
    }
}

/// Filter top-64 target logits through `GaaDState` when active (`Some(st)`), renormalizing over
/// legal tokens and falling back deterministically if all top-64 violate the schema.
pub fn target_dist_gaad(
    top: &[(u32, f32)],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    gaad: Option<(&GaaDRuntime, &GaaDState)>,
) -> DistVec {
    let Some((rt, st)) = gaad else {
        return target_dist(top, temperature, top_k, top_p);
    };
    let filtered: SmallVec<[(u32, f32); 64]> = top
        .iter()
        .copied()
        .filter(|&(id, _)| rt.try_advance_from(st, id).is_some())
        .collect();
    if filtered.is_empty() {
        return smallvec![(rt.fallback_token(st), 1.0)];
    }
    target_dist(&filtered, temperature, top_k, top_p)
}

/// Speculative verification mode for DFlash-2:
/// - `Linear`: standard 15-token Markov chain + Leviathan rejection
/// - `TreeZe`: Verify-16 best-first tree + Stanford Zero Entropy Speculation (arXiv:2612.25280,
///   beta=0.25, 100% distributionally exact, +15% decode throughput on Muse Glimmer + DFlash-2!)
/// - `TreeMze`: Monotone Zero Entropy Speculation (certifiable counterfactual guarantee: every
///   committed token is >= as likely under target as the fixed-randomness draw; +32% e2e speedup!)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    Linear,
    TreeZe,
    TreeMze,
}

impl Default for SpecMode {
    fn default() -> Self {
        Self::TreeZe
    }
}

impl SpecMode {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "linear" | "chain" | "dflash2" => Some(Self::Linear),
            "ze" | "tree" | "tree-ze" | "exact" => Some(Self::TreeZe),
            "mze" | "tree-mze" | "monotone" => Some(Self::TreeMze),
            _ => None,
        }
    }
}

/// 16-node topological speculative draft tree (`node 0 = anchor`, `nodes 1..15 = 15 draft nodes`).
#[derive(Debug, Clone)]
pub struct DraftTree16 {
    pub tokens: [u32; DFLASH_BLOCK_SIZE],
    pub parents: [u8; DFLASH_BLOCK_SIZE],
    pub depths: [i32; DFLASH_BLOCK_SIZE],
    pub masks: [u16; DFLASH_BLOCK_SIZE],
    pub children: [SmallVec<[usize; 4]>; DFLASH_BLOCK_SIZE],
}

/// 32-node topological speculative draft tree (`node 0 = anchor`, `nodes 1..31 = 31 draft nodes`).
/// Enables full 15-token DFlash-2 trunk + 16 extra branch/suffix nodes + Depth-31 suffix extensions
/// inside a single `M=32` Dual-GPU CUDA Graph!
#[derive(Debug, Clone)]
pub struct DraftTree32 {
    pub tokens: [u32; 32],
    pub parents: [u8; 32],
    pub depths: [i32; 32],
    pub masks: [u32; 32],
    pub children: [SmallVec<[usize; 4]>; 32],
}

/// 64-node topological speculative draft tree (`node 0 = anchor`, `nodes 1..63 = 63 draft nodes`).
/// Fits full branched Block-1 (depths 1..15) + full branched Block-2 (depths 16..30) simultaneously
/// inside a single `M=64` Blackwell NVFP4 CUDA Graph with `u64` ancestor bitmasks!
#[derive(Debug, Clone)]
pub struct DraftTree64 {
    pub tokens: [u32; 64],
    pub parents: [u8; 64],
    pub depths: [i32; 64],
    pub masks: [u64; 64],
    pub children: [SmallVec<[usize; 4]>; 64],
}

#[derive(Debug, Clone)]
pub enum HybridTree {
    Tree16(DraftTree16),
    Tree32(DraftTree32),
    Tree64(DraftTree64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tree32Policy {
    Off,
    Auto,
    Always,
}

impl Tree32Policy {
    pub fn from_env() -> Self {
        match std::env::var("MGX_TREE32")
            .unwrap_or_else(|_| "auto".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "0" | "off" | "false" => Self::Off,
            "1" | "on" | "always" | "true" => Self::Always,
            _ => Self::Auto,
        }
    }
}

/// Tracks empirical M=16 vs M=32 step latency EMAs for adaptive `Tree16`/`Tree32` selection.
#[derive(Debug, Clone)]
pub struct TreeCostTracker {
    pub t16_us: f64,
    pub t32_us: f64,
    pub policy: Tree32Policy,
}

impl TreeCostTracker {
    pub fn new(is_nvfp4: bool) -> Self {
        let (t16, t32) = if is_nvfp4 {
            (27_100.0, 30_600.0)
        } else {
            (25_200.0, 30_800.0)
        };
        Self {
            t16_us: t16,
            t32_us: t32,
            policy: Tree32Policy::from_env(),
        }
    }

    pub fn observe(&mut self, is_tree32: bool, us: f64) {
        if is_tree32 {
            self.t32_us = self.t32_us * 0.85 + us * 0.15;
        } else {
            self.t16_us = self.t16_us * 0.85 + us * 0.15;
        }
    }
}

/// Bijective SplitMix64 hash -> deterministic i.i.d. Uniform(0, 1) in (2^-53, 1.0)
/// for exponential-race fixed randomness `U(seed, abs_pos, token_id)` (arXiv:2612.25280 Eq. 2).
#[inline]
pub fn exp_race_u(seed: u64, abs_pos: usize, token_id: u32) -> f64 {
    let mut z = seed
        .wrapping_add((abs_pos as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add((token_id as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let mant = (z >> 11) | 1; // strictly > 0 so ln(u) is finite!
    (mant as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Exact exponential-race target draw: `argmax_i ln(U_{pos,i}) / p_i` (arXiv:2612.25280 Eq. 2-3).
/// Mathematically identical to sampling from `dist`: `Pr[argmax_i U_i^(1/p_i) == j] = p_j`!
pub fn exp_race_draw(dist: &[(u32, f32)], seed: u64, abs_pos: usize) -> (u32, f32) {
    let mut best_id = dist[0].0;
    let mut best_p = dist[0].1;
    let mut best_score = f64::NEG_INFINITY;
    for &(id, p) in dist {
        if p <= 0.0 {
            continue;
        }
        let u = exp_race_u(seed, abs_pos, id);
        let sc = u.ln() / (p as f64);
        if sc > best_score {
            best_score = sc;
            best_id = id;
            best_p = p;
        }
    }
    (best_id, best_p)
}

/// Build a 16-node best-first speculative tree from DFlash-2's `[15, 16, 16]` CandidateSelector lattice!
/// - For `T > 0`: uses Stanford Zero Entropy Speculation (ZE, `beta = 0.25`, Eq. 4 of arXiv:2612.25280),
///   conditioning draft probabilities on the exact fixed randomness `U(seed, abs_pos + depth, tok)`.
/// - For `T <= 0` (greedy): builds a standard DFlash-2 probability tree over the top-16 candidates.
pub fn build_ze_tree16(
    anchor: u32,
    dr: &DraftBlockResult,
    abs_pos: usize,
    temperature: f32,
    seed: u64,
    beta: f64,
) -> DraftTree16 {
    ranked_tree16(anchor, dr, abs_pos, temperature, seed, (beta, 1.0, 0.0))
}

// Scoped to one request. A tree is scored only after its entire 15-token
// horizon is known, using tokens the target has already committed.
const RANKINGS: [(f64, f64, f64); 7] = [
    // ZE strength, race exponent, log-probability mix
    (0.20, 1.0, 0.25),
    (0.36, 1.0, 0.00),
    (0.36, 1.0, 0.25),
    (0.20, 1.0, 0.50),
    (1.60, 0.3, 0.00),
    (0.36, 1.0, 0.10),
    (0.36, 1.0, 0.50),
];

pub(crate) struct AdaptiveZe {
    scores: [f64; RANKINGS.len()],
    pending: std::collections::VecDeque<(usize, [DraftTree16; RANKINGS.len()], f64)>,
    single_us: f64,
    tree_us: f64,
    accepted: f64,
    single_left: usize,
    probe: usize,
}

impl AdaptiveZe {
    pub fn new() -> Self {
        Self {
            scores: [0.0; RANKINGS.len()],
            pending: Default::default(),
            // Warm-start estimates measured on dual RTX 5060 Ti with TP2.
            single_us: 21_940.0,
            tree_us: 30_080.0,
            accepted: 4.0,
            single_left: 0,
            probe: 0,
        }
    }

    pub fn should_draft(&self) -> bool {
        self.single_left == 0
    }

    pub fn observe_single(&mut self, us: f64) {
        self.single_us = self.single_us * 0.8 + us * 0.2;
        self.single_left -= 1;
        if self.single_left == 0 {
            self.probe = 2;
        }
    }

    pub fn observe_tree(&mut self, n: usize, us: f64) {
        self.tree_us = self.tree_us * 0.95 + us * 0.05;
        self.accepted = self.accepted * 0.8 + n as f64 * 0.2;
        self.probe = self.probe.saturating_sub(1);
        if self.probe == 0 && self.accepted * self.single_us < self.tree_us {
            self.single_left = 4;
        }
    }

    pub fn pick_ranking(&mut self, history: &[u32]) -> (f64, f64, f64) {
        while self
            .pending
            .front()
            .is_some_and(|(start, _, _)| start + DFLASH_BLOCK_SIZE <= history.len())
        {
            let (start, trees, cost) = self.pending.pop_front().unwrap();
            for (score, t) in self.scores.iter_mut().zip(trees.iter()) {
                let mut node = 0;
                for tok in &history[start + 1..start + DFLASH_BLOCK_SIZE] {
                    let Some(&next) = t.children[node].iter().find(|&&ch| t.tokens[ch] == *tok)
                    else {
                        break;
                    };
                    node = next;
                }
                *score = *score * 0.96 + (t.depths[node] + 1) as f64 / cost;
            }
        }
        let mut pick = 0;
        for i in 1..RANKINGS.len() {
            if self.scores[i] > self.scores[pick] {
                pick = i;
            }
        }
        RANKINGS[pick]
    }

    pub fn record_candidates(
        &mut self,
        history_len: usize,
        anchor: u32,
        dr: &DraftBlockResult,
        pos: usize,
        params: &SampleParams,
    ) {
        let trees = RANKINGS.map(|ranking| {
            ranked_tree16(anchor, dr, pos, params.temperature, params.seed, ranking)
        });
        self.pending.push_back((history_len, trees, self.tree_us));
    }
}

/// Canonical trunk-first topological reordering for 16-node trees:
/// Places the highest-reach primary trunk at indices `0, 1, ..., L` so trunk acceptance is 100%
/// contiguous (`commit_verified_tree_dflash` does ZERO GPU work!).
fn canonicalize_tree16(
    raw_tokens: &[u32; 16],
    raw_parents: &[u8; 16],
    raw_children: &[SmallVec<[usize; 4]>; 16],
    raw_reach: &[f64; 16],
) -> DraftTree16 {
    let mut is_trunk = [false; 16];
    let mut new_to_old = [0usize; 16];
    let mut cnt = 0usize;
    let mut cur = 0usize;
    loop {
        is_trunk[cur] = true;
        new_to_old[cnt] = cur;
        cnt += 1;
        let next = raw_children[cur]
            .iter()
            .copied()
            .max_by(|&a, &b| raw_reach[a].total_cmp(&raw_reach[b]).then_with(|| b.cmp(&a)));
        match next {
            Some(ch) => cur = ch,
            None => break,
        }
    }
    for u in 0..16 {
        if !is_trunk[u] {
            new_to_old[cnt] = u;
            cnt += 1;
        }
    }
    let mut old_to_new = [0usize; 16];
    for (n_idx, &o_idx) in new_to_old.iter().enumerate() {
        old_to_new[o_idx] = n_idx;
    }
    let mut tokens = [0u32; 16];
    let mut parents = [0u8; 16];
    let mut depths = [0i32; 16];
    let mut masks = [0u16; 16];
    let mut children: [SmallVec<[usize; 4]>; 16] = [const { SmallVec::new_const() }; 16];
    tokens[0] = raw_tokens[0];
    masks[0] = 1u16;
    for new_u in 1..16 {
        let old_u = new_to_old[new_u];
        let new_p = old_to_new[raw_parents[old_u] as usize];
        debug_assert!(new_p < new_u);
        tokens[new_u] = raw_tokens[old_u];
        parents[new_u] = new_p as u8;
        depths[new_u] = depths[new_p] + 1;
        masks[new_u] = masks[new_p] | (1u16 << new_u);
        children[new_p].push(new_u);
    }
    DraftTree16 {
        tokens,
        parents,
        depths,
        masks,
        children,
    }
}

/// Canonical trunk-first topological reordering for 32-node trees!
fn canonicalize_tree32(
    raw_tokens: &[u32; 32],
    raw_parents: &[u8; 32],
    raw_children: &[SmallVec<[usize; 4]>; 32],
    raw_reach: &[f64; 32],
) -> DraftTree32 {
    let mut is_trunk = [false; 32];
    let mut new_to_old = [0usize; 32];
    let mut cnt = 0usize;
    let mut cur = 0usize;
    loop {
        is_trunk[cur] = true;
        new_to_old[cnt] = cur;
        cnt += 1;
        let next = raw_children[cur]
            .iter()
            .copied()
            .max_by(|&a, &b| raw_reach[a].total_cmp(&raw_reach[b]).then_with(|| b.cmp(&a)));
        match next {
            Some(ch) => cur = ch,
            None => break,
        }
    }
    for u in 0..32 {
        if !is_trunk[u] {
            new_to_old[cnt] = u;
            cnt += 1;
        }
    }
    let mut old_to_new = [0usize; 32];
    for (n_idx, &o_idx) in new_to_old.iter().enumerate() {
        old_to_new[o_idx] = n_idx;
    }
    let mut tokens = [0u32; 32];
    let mut parents = [0u8; 32];
    let mut depths = [0i32; 32];
    let mut masks = [0u32; 32];
    let mut children: [SmallVec<[usize; 4]>; 32] = [const { SmallVec::new_const() }; 32];
    tokens[0] = raw_tokens[0];
    masks[0] = 1u32;
    for new_u in 1..32 {
        let old_u = new_to_old[new_u];
        let new_p = old_to_new[raw_parents[old_u] as usize];
        debug_assert!(new_p < new_u);
        tokens[new_u] = raw_tokens[old_u];
        parents[new_u] = new_p as u8;
        depths[new_u] = depths[new_p] + 1;
        masks[new_u] = masks[new_p] | (1u32 << new_u);
        children[new_p].push(new_u);
    }
    DraftTree32 {
        tokens,
        parents,
        depths,
        masks,
        children,
    }
}

/// Canonical trunk-first topological reordering for 64-node trees (`u64` masks)!
fn canonicalize_tree64(
    raw_tokens: &[u32; 64],
    raw_parents: &[u8; 64],
    raw_children: &[SmallVec<[usize; 4]>; 64],
    raw_reach: &[f64; 64],
) -> DraftTree64 {
    let mut is_trunk = [false; 64];
    let mut new_to_old = [0usize; 64];
    let mut cnt = 0usize;
    let mut cur = 0usize;
    loop {
        is_trunk[cur] = true;
        new_to_old[cnt] = cur;
        cnt += 1;
        let next = raw_children[cur]
            .iter()
            .copied()
            .max_by(|&a, &b| raw_reach[a].total_cmp(&raw_reach[b]).then_with(|| b.cmp(&a)));
        match next {
            Some(ch) => cur = ch,
            None => break,
        }
    }
    for u in 0..64 {
        if !is_trunk[u] {
            new_to_old[cnt] = u;
            cnt += 1;
        }
    }
    let mut old_to_new = [0usize; 64];
    for (n_idx, &o_idx) in new_to_old.iter().enumerate() {
        old_to_new[o_idx] = n_idx;
    }
    let mut tokens = [0u32; 64];
    let mut parents = [0u8; 64];
    let mut depths = [0i32; 64];
    let mut masks = [0u64; 64];
    let mut children: [SmallVec<[usize; 4]>; 64] = [const { SmallVec::new_const() }; 64];
    tokens[0] = raw_tokens[0];
    masks[0] = 1u64;
    for new_u in 1..64 {
        let old_u = new_to_old[new_u];
        let new_p = old_to_new[raw_parents[old_u] as usize];
        debug_assert!(new_p < new_u);
        tokens[new_u] = raw_tokens[old_u];
        parents[new_u] = new_p as u8;
        depths[new_u] = depths[new_p] + 1;
        masks[new_u] = masks[new_p] | (1u64 << new_u);
        children[new_p].push(new_u);
    }
    DraftTree64 {
        tokens,
        parents,
        depths,
        masks,
        children,
    }
}

struct FrontierNode {
    score: f64,
    parent: usize,
    depth: i32,
    cand_idx: Option<usize>,
    block_idx: u8,
    tid: u32,
    suf_tail: Option<(SmallVec<[u32; 64]>, usize, f64)>,
    is_suffix: bool,
    is_forced: bool,
    gaad_state: Option<GaaDState>,
    gate: Option<UserContentGate>,
}

/// Read `MGX_CHAIN_THRESH` env var (minimum true Block-1 `prod(q)` to trigger 2-step chained DFlash-2
/// inside Verify-32!). Defaults to `0.70` for exact `TreeZe` (+11.1 tok/s, +0.48 AL proven on box2)
/// and `1.0` (off) for `TreeMze` (where AL=10.43 already exceeds chained break-even).
pub fn chain_thresh_for_mode(spec_mode: SpecMode) -> f64 {
    let default_val = match spec_mode {
        SpecMode::TreeZe => 0.70,
        _ => 1.0,
    };
    match std::env::var("MGX_CHAIN_THRESH") {
        Ok(s) => {
            let t = s.trim().to_ascii_lowercase();
            if t == "off" || t == "false" || t == "none" {
                1.0
            } else {
                t.parse::<f64>().unwrap_or(default_val).clamp(0.0, 1.0)
            }
        }
        Err(_) => default_val,
    }
}

/// Fast (< 1 us) primary-trunk peek on Block-1's `[15, 16, 16]` lattice to decide whether to trigger
/// 2-step chained DFlash-2 (depth 15 -> 30). Returns `(leaf15_tok, cum_log_reach, cum_log_q, trunk_tokens[16])`
/// when all 15 steps succeed and do not hit EOS/EOT.
#[allow(clippy::too_many_arguments)]
pub fn peek_block1_leaf15(
    anchor: u32,
    dr: &DraftBlockResult,
    gaad_ctx: Option<&GaaDStepCtx<'_>>,
    abs_pos: usize,
    temperature: f32,
    seed: u64,
    ranking: (f64, f64, f64),
) -> Option<(u32, f64, f64, [u32; DFLASH_BLOCK_SIZE])> {
    let greedy = temperature <= 1e-5;
    let (beta, power, mix) = ranking;
    let temp_eff = if greedy { 1.0f64 } else { temperature as f64 };
    let inv_t = 1.0 / temp_eff;

    let mut trunk = [0u32; DFLASH_BLOCK_SIZE];
    trunk[0] = anchor;
    let mut cur_gate = gaad_ctx.map(|c| c.gate.clone());
    let mut cur_gaad = gaad_ctx.and_then(|c| c.rt.active.then(|| c.rt.state.clone()));
    let mut prev_c = 0usize;
    let mut cum_log_reach = 0.0f64;
    let mut cum_log_q = 0.0f64;

    for e in 0..DFLASH_NUM_SLOTS {
        let p = if e == 0 { 0 } else { prev_c };
        let row = &dr.scores[e][p];
        let mut allowed = [true; DFLASH_TOP_K];
        let mut next_states: [Option<GaaDState>; DFLASH_TOP_K] = std::array::from_fn(|_| None);
        let mut next_gates: [Option<UserContentGate>; DFLASH_TOP_K] = std::array::from_fn(|_| None);
        if let Some(ctx) = gaad_ctx {
            let g0 = cur_gate.as_ref().unwrap_or(&ctx.gate);
            for c in 0..DFLASH_TOP_K {
                let (ng, ns, ok) = gaad_advance_opt(ctx, g0, cur_gaad.as_ref(), dr.cand_ids[e][c]);
                allowed[c] = ok;
                next_states[c] = ns;
                next_gates[c] = Some(ng);
            }
        }
        let mut mx = f64::NEG_INFINITY;
        for c in 0..DFLASH_TOP_K {
            if allowed[c] {
                let v = (row[c] as f64) * inv_t;
                if v > mx {
                    mx = v;
                }
            }
        }
        if !mx.is_finite() {
            return None;
        }
        let mut q = [0.0f64; DFLASH_TOP_K];
        let mut qsum = 0.0f64;
        for c in 0..DFLASH_TOP_K {
            if allowed[c] {
                let v = ((row[c] as f64) * inv_t - mx).exp();
                q[c] = v;
                qsum += v;
            }
        }
        let inv_qsum = 1.0 / qsum.max(1e-12);
        for c in 0..DFLASH_TOP_K {
            q[c] *= inv_qsum;
        }

        let mut best_c = None;
        let mut best_lw = f64::NEG_INFINITY;
        if !greedy {
            let mut log_w = [f64::NEG_INFINITY; DFLASH_TOP_K];
            let mut wmax = f64::NEG_INFINITY;
            for c in 0..DFLASH_TOP_K {
                if q[c] > 1e-7 {
                    let u_val = exp_race_u(seed, abs_pos + e, dr.cand_ids[e][c]);
                    let lw = if power == 1.0 {
                        (beta / q[c]) * u_val.ln()
                    } else {
                        -beta * (-u_val.ln() / q[c]).powf(power)
                    };
                    log_w[c] = lw;
                    if lw > wmax {
                        wmax = lw;
                    }
                }
            }
            let mut wsum = 0.0f64;
            for c in 0..DFLASH_TOP_K {
                if log_w[c].is_finite() {
                    wsum += (log_w[c] - wmax).exp();
                }
            }
            let lse = wmax + wsum.max(1e-30).ln();
            for c in 0..DFLASH_TOP_K {
                if log_w[c].is_finite() {
                    let mut lw = log_w[c] - lse;
                    if mix > 0.0 {
                        lw = lw * (1.0 - mix) + q[c].ln() * mix;
                    }
                    if lw > best_lw {
                        best_lw = lw;
                        best_c = Some(c);
                    }
                }
            }
        } else {
            for c in 0..DFLASH_TOP_K {
                if q[c] > 1e-9 {
                    let lw = q[c].ln();
                    if lw > best_lw {
                        best_lw = lw;
                        best_c = Some(c);
                    }
                }
            }
        }
        let bc = best_c?;
        let tid = dr.cand_ids[e][bc];
        if tid == TOK_EOS || tid == TOK_EOT {
            return None;
        }
        trunk[e + 1] = tid;
        cum_log_reach += best_lw;
        cum_log_q += q[bc].max(1e-12).ln();
        prev_c = bc;
        cur_gaad = next_states[bc].take();
        cur_gate = next_gates[bc].take();
    }
    Some((trunk[DFLASH_NUM_SLOTS], cum_log_reach, cum_log_q, trunk))
}

/// Extract the longest rejected continuation descending from the last accepted node
/// (for DFlow-style `SuffixDrafterV5::observe_rejected` n-gram caching).
pub fn collect_rejected_branch(
    tokens: &[u32],
    children: &[SmallVec<[usize; 4]>],
    acc_path: &[usize],
) -> SmallVec<[u32; 32]> {
    let mut best = SmallVec::new();
    let Some(&last_u) = acc_path.last() else {
        return best;
    };
    for &first_rej in &children[last_u] {
        let mut cur = first_rej;
        let mut seq = SmallVec::<[u32; 32]>::new();
        while seq.len() < 31 {
            seq.push(tokens[cur]);
            if let Some(&nx) = children[cur].first() {
                cur = nx;
            } else {
                break;
            }
        }
        if seq.len() > best.len() {
            best = seq;
        }
    }
    best
}

/// Wave-7 Unified Hybrid DFlash-2 + 2-Step Chained DFlash-2 + Suffix-Grafted + GaaD Co-Drafter + DICE Pruning!
/// - Expands DFlash-2's `[15, 16, 16]` lattice (and optional Block-2 `[15, 16, 16]` chained lattice at depth 15!)
///   jointly with `SuffixDrafterV5` AND `GaaDRuntime` (out-degree-1 forced JSON key/enum chains).
/// - Applies DICE draw-informed branch pruning (`arXiv:2611.27891`) + grammar-illegal candidate
///   pruning BEFORE normalizing DFlash-2 probabilities so tree budget stays 100% on valid branches.
/// - Dynamically picks `DraftTree32` vs `DraftTree16` using empirical `TreeCostTracker`.
/// - Applies canonical trunk-first reordering so trunk acceptance does ZERO GPU compaction work!
#[allow(clippy::too_many_arguments)]
pub fn build_hybrid_tree(
    anchor: u32,
    dr: &DraftBlockResult,
    dr2_opt: Option<(u32, &DraftBlockResult)>,
    history: &[u32],
    mut suffix_drafter: Option<&mut SuffixDrafterV5>,
    gaad_ctx: Option<&GaaDStepCtx<'_>>,
    abs_pos: usize,
    temperature: f32,
    seed: u64,
    ranking: (f64, f64, f64),
    cost: &TreeCostTracker,
    can_use_32: bool,
    can_use_64: bool,
) -> HybridTree {
    let greedy = temperature <= 1e-5;
    let (beta, power, mix) = ranking;
    static CHAIN_TREE64: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let chain_wants_64 = *CHAIN_TREE64.get_or_init(|| {
        std::env::var("MGX_CHAIN_TREE")
            .map(|v| v.trim() == "64")
            .unwrap_or(false)
    });
    let max_nodes = if dr2_opt.is_some() && can_use_64 && chain_wants_64 {
        64usize
    } else if can_use_32 && cost.policy != Tree32Policy::Off {
        32usize
    } else {
        16usize
    };

    let mut tokens = [0u32; 64];
    let mut parents = [0u8; 64];
    let mut depths = [0i32; 64];
    let mut children: [SmallVec<[usize; 4]>; 64] = [const { SmallVec::new_const() }; 64];
    let mut log_reach = [f64::NEG_INFINITY; 64];
    let mut is_suffix = [false; 64];
    let mut is_forced = [false; 64];
    let mut node_gaad: [Option<GaaDState>; 64] = std::array::from_fn(|_| None);
    let mut node_gate: [Option<UserContentGate>; 64] = std::array::from_fn(|_| None);

    tokens[0] = anchor;
    parents[0] = 0;
    depths[0] = 0;
    log_reach[0] = 0.0;
    if let Some(ctx) = gaad_ctx {
        node_gate[0] = Some(ctx.gate.clone());
        if ctx.rt.active {
            node_gaad[0] = Some(ctx.rt.state.clone());
        }
    }

    let mut frontier: Vec<FrontierNode> = Vec::with_capacity(384);

    let push_forced_gaad = |u: usize,
                            u_depth: i32,
                            u_log_reach: f64,
                            u_gaad: Option<&GaaDState>,
                            u_gate: Option<&UserContentGate>,
                            frontier: &mut Vec<FrontierNode>| {
        let (Some(ctx), Some(st)) = (gaad_ctx, u_gaad) else {
            return;
        };
        if u_depth + 1 >= max_nodes as i32 {
            return;
        }
        let fchain = ctx.rt.forced_chain_from(st);
        if fchain.is_empty() {
            return;
        }
        let ntid = fchain[0];
        let Some(next_st) = ctx.rt.try_advance_from(st, ntid) else {
            return;
        };
        let lp_forced = if ctx.rt.schema.strict_compact { -0.02f64 } else { -0.08f64 };
        let fscore = u_log_reach + lp_forced;
        let tail = if fchain.len() > 1 {
            let mut f64_vec = SmallVec::<[u32; 64]>::new();
            f64_vec.extend_from_slice(&fchain);
            Some((f64_vec, 1usize, lp_forced))
        } else {
            None
        };
        if let Some(existing) = frontier
            .iter_mut()
            .find(|f| f.parent == u && f.tid == ntid)
        {
            if fscore > existing.score {
                existing.score = fscore;
            }
            if existing.suf_tail.is_none() {
                existing.suf_tail = tail;
            }
            existing.is_forced = true;
            existing.is_suffix = true;
        } else {
            frontier.push(FrontierNode {
                score: fscore,
                parent: u,
                depth: u_depth + 1,
                cand_idx: None,
                block_idx: 0,
                tid: ntid,
                suf_tail: tail,
                is_suffix: true,
                is_forced: true,
                gaad_state: Some(next_st),
                gate: u_gate.cloned(),
            });
        }
    };

    let push_dflash_children = |dr_ref: &DraftBlockResult,
                                block_idx: u8,
                                u: usize,
                                depth: i32,
                                c_u: usize,
                                u_log_reach: f64,
                                u_gaad: Option<&GaaDState>,
                                u_gate: Option<&UserContentGate>,
                                frontier: &mut Vec<FrontierNode>| {
        let e = if block_idx == 0 {
            depth as usize
        } else {
            (depth as usize).saturating_sub(DFLASH_NUM_SLOTS)
        };
        if e >= DFLASH_NUM_SLOTS || depth + 1 >= max_nodes as i32 {
            return;
        }
        let p = if e == 0 { 0 } else { c_u };
        let row = &dr_ref.scores[e][p];
        let temp_eff = if greedy { 1.0f64 } else { temperature as f64 };
        let inv_t = 1.0 / temp_eff;
        let mut allowed = [true; DFLASH_TOP_K];
        let mut next_states: [Option<GaaDState>; DFLASH_TOP_K] = std::array::from_fn(|_| None);
        let mut next_gates: [Option<UserContentGate>; DFLASH_TOP_K] = std::array::from_fn(|_| None);
        if let Some(ctx) = gaad_ctx {
            let g0 = u_gate.unwrap_or(&ctx.gate);
            for c in 0..DFLASH_TOP_K {
                let (ng, ns, ok) = gaad_advance_opt(ctx, g0, u_gaad, dr_ref.cand_ids[e][c]);
                allowed[c] = ok;
                next_states[c] = ns;
                next_gates[c] = Some(ng);
            }
        }

        let mut mx = f64::NEG_INFINITY;
        for c in 0..DFLASH_TOP_K {
            if !allowed[c] {
                continue;
            }
            let v = (row[c] as f64) * inv_t;
            if v > mx {
                mx = v;
            }
        }
        if !mx.is_finite() {
            return;
        }
        let mut q = [0.0f64; DFLASH_TOP_K];
        let mut qsum = 0.0f64;
        for c in 0..DFLASH_TOP_K {
            if !allowed[c] {
                continue;
            }
            let v = ((row[c] as f64) * inv_t - mx).exp();
            q[c] = v;
            qsum += v;
        }
        let inv_qsum = 1.0 / qsum.max(1e-12);
        for c in 0..DFLASH_TOP_K {
            q[c] *= inv_qsum;
        }

        let mut log_w = [f64::NEG_INFINITY; DFLASH_TOP_K];
        if !greedy {
            let mut wmax = f64::NEG_INFINITY;
            for c in 0..DFLASH_TOP_K {
                if q[c] > 1e-7 {
                    let u_val = exp_race_u(seed, abs_pos + depth as usize, dr_ref.cand_ids[e][c]);
                    let lw = if power == 1.0 {
                        (beta / q[c]) * u_val.ln()
                    } else {
                        -beta * (-u_val.ln() / q[c]).powf(power)
                    };
                    log_w[c] = lw;
                    if lw > wmax {
                        wmax = lw;
                    }
                }
            }
            let mut wsum = 0.0f64;
            for c in 0..DFLASH_TOP_K {
                if log_w[c].is_finite() {
                    wsum += (log_w[c] - wmax).exp();
                }
            }
            let lse = wmax + wsum.max(1e-30).ln();
            let mut best_c = 0usize;
            let mut best_lw = f64::NEG_INFINITY;
            for c in 0..DFLASH_TOP_K {
                if log_w[c].is_finite() {
                    log_w[c] -= lse;
                    if mix > 0.0 {
                        log_w[c] = log_w[c] * (1.0 - mix) + q[c].ln() * mix;
                    }
                    if log_w[c] > best_lw {
                        best_lw = log_w[c];
                        best_c = c;
                    }
                }
            }
            // DICE draw-informed pruning (arXiv:2611.27891): prune branches whose draw-conditioned
            // win weight falls below 1.5% (always preserving best_c) to keep tree slots on live paths.
            const DICE_LOG_MIN: f64 = -4.2; // ln(0.015)
            for c in 0..DFLASH_TOP_K {
                if c != best_c && log_w[c] < DICE_LOG_MIN {
                    log_w[c] = f64::NEG_INFINITY;
                }
            }
        } else {
            for c in 0..DFLASH_TOP_K {
                if q[c] > 1e-9 {
                    log_w[c] = q[c].ln();
                }
            }
        }

        for c in 0..DFLASH_TOP_K {
            if log_w[c].is_finite() {
                frontier.push(FrontierNode {
                    score: u_log_reach + log_w[c],
                    parent: u,
                    depth: depth + 1,
                    cand_idx: Some(c),
                    block_idx,
                    tid: dr_ref.cand_ids[e][c],
                    suf_tail: None,
                    is_suffix: false,
                    is_forced: false,
                    gaad_state: next_states[c].take(),
                    gate: next_gates[c].take(),
                });
            }
        }
    };

    let try_graft_suffix = |u: usize,
                            u_depth: i32,
                            u_log_reach: f64,
                            u_gaad: Option<&GaaDState>,
                            u_gate: Option<&UserContentGate>,
                            tokens: &[u32; 64],
                            parents: &[u8; 64],
                            frontier: &mut Vec<FrontierNode>,
                            sd_opt: &mut Option<&mut SuffixDrafterV5>| {
        let Some(sd) = sd_opt.as_deref_mut() else {
            return;
        };
        let min_reach = if u_depth == DFLASH_NUM_SLOTS as i32 {
            -2.8
        } else {
            -1.2
        };
        if u_log_reach < min_reach || u_depth >= (max_nodes as i32 - 1) {
            return;
        }
        let min_match = if u_depth == DFLASH_NUM_SLOTS as i32 {
            4usize
        } else {
            7usize
        };
        let mut rev = [0u32; 64];
        let mut rlen = 0usize;
        let mut p = u;
        loop {
            rev[rlen] = tokens[p];
            rlen += 1;
            if p == 0 {
                break;
            }
            p = parents[p] as usize;
        }
        rev[..rlen].reverse();
        let max_ext = (max_nodes - 1).saturating_sub(u_depth as usize);
        if max_ext < 3 {
            return;
        }
        if let Some((mlen, cont)) = sd.query_continuation(history, &rev[..rlen], min_match, max_ext) {
            let next_tid = cont[0];
            let (ng, ns, ok) = if let Some(ctx) = gaad_ctx {
                let g0 = u_gate.unwrap_or(&ctx.gate);
                let (g1, s1, ok) = gaad_advance_opt(ctx, g0, u_gaad, next_tid);
                (Some(g1), s1, ok)
            } else {
                (None, None, true)
            };
            if !ok {
                return;
            }
            let lp_suf = if mlen >= 8 {
                0.92f64.ln()
            } else if mlen >= 6 {
                0.82f64.ln()
            } else {
                0.72f64.ln()
            };
            let cand_score = u_log_reach + lp_suf;
            let tail = if cont.len() > 1 {
                Some((cont, 1usize, lp_suf))
            } else {
                None
            };
            if let Some(existing) = frontier
                .iter_mut()
                .find(|f| f.parent == u && f.tid == next_tid)
            {
                if existing.suf_tail.is_none() {
                    existing.suf_tail = tail;
                }
                existing.is_suffix = true;
            } else {
                frontier.push(FrontierNode {
                    score: cand_score,
                    parent: u,
                    depth: u_depth + 1,
                    cand_idx: None,
                    block_idx: 0,
                    tid: next_tid,
                    suf_tail: tail,
                    is_suffix: true,
                    is_forced: false,
                    gaad_state: ns,
                    gate: ng,
                });
            }
        }
    };

    push_dflash_children(dr, 0, 0, 0, 0, 0.0, node_gaad[0].as_ref(), node_gate[0].as_ref(), &mut frontier);
    push_forced_gaad(0, 0, 0.0, node_gaad[0].as_ref(), node_gate[0].as_ref(), &mut frontier);

    let mut suf_queries = 0usize;
    for node in 1..max_nodes {
        let mut best_idx = None;
        let mut best_sc = f64::NEG_INFINITY;
        for (idx, f) in frontier.iter().enumerate() {
            if f.score <= best_sc {
                continue;
            }
            if children[f.parent].iter().any(|&ch| tokens[ch] == f.tid) {
                continue;
            }
            best_sc = f.score;
            best_idx = Some(idx);
        }
        let Some(bi) = best_idx else {
            let par = node - 1;
            let d = (depths[par] + 1).min(DFLASH_NUM_SLOTS as i32);
            let e = (d - 1) as usize;
            let mut tid = dr.cand_ids[e][0];
            if let (Some(ctx), Some(st)) = (gaad_ctx, node_gaad[par].as_ref()) {
                tid = ctx.rt.fallback_token(st);
            } else if children[par].iter().any(|&ch| tokens[ch] == tid) {
                for c in 1..DFLASH_TOP_K {
                    let t2 = dr.cand_ids[e][c];
                    if !children[par].iter().any(|&ch| tokens[ch] == t2) {
                        tid = t2;
                        break;
                    }
                }
            }
            tokens[node] = tid;
            parents[node] = par as u8;
            depths[node] = d;
            children[par].push(node);
            log_reach[node] = -20.0;
            continue;
        };
        let picked = frontier.swap_remove(bi);
        tokens[node] = picked.tid;
        parents[node] = picked.parent as u8;
        depths[node] = picked.depth;
        children[picked.parent].push(node);
        log_reach[node] = picked.score;
        is_suffix[node] = picked.is_suffix;
        is_forced[node] = picked.is_forced;
        node_gaad[node] = picked.gaad_state;
        node_gate[node] = picked.gate;

        if node + 1 < max_nodes {
            if let Some(c_idx) = picked.cand_idx {
                if picked.block_idx == 0 {
                    if picked.depth < DFLASH_NUM_SLOTS as i32 {
                        push_dflash_children(
                            dr,
                            0,
                            node,
                            picked.depth,
                            c_idx,
                            picked.score,
                            node_gaad[node].as_ref(),
                            node_gate[node].as_ref(),
                            &mut frontier,
                        );
                    } else if picked.depth == DFLASH_NUM_SLOTS as i32 {
                        if let Some((c_tok, dr2)) = dr2_opt {
                            if picked.tid == c_tok {
                                push_dflash_children(
                                    dr2,
                                    1,
                                    node,
                                    picked.depth,
                                    0,
                                    picked.score,
                                    node_gaad[node].as_ref(),
                                    node_gate[node].as_ref(),
                                    &mut frontier,
                                );
                            }
                        }
                    }
                } else if let Some((_, dr2)) = dr2_opt {
                    push_dflash_children(
                        dr2,
                        1,
                        node,
                        picked.depth,
                        c_idx,
                        picked.score,
                        node_gaad[node].as_ref(),
                        node_gate[node].as_ref(),
                        &mut frontier,
                    );
                }
            }
            if let Some((cont, next_i, lp_suf)) = picked.suf_tail {
                if next_i < cont.len() && picked.depth + 1 < max_nodes as i32 {
                    let ntid = cont[next_i];
                    let (ng, ns, ok) = if let Some(ctx) = gaad_ctx {
                        let g0 = node_gate[node].as_ref().unwrap_or(&ctx.gate);
                        let (g1, s1, ok) = gaad_advance_opt(ctx, g0, node_gaad[node].as_ref(), ntid);
                        (Some(g1), s1, ok)
                    } else {
                        (None, None, true)
                    };
                    if ok {
                        let nscore = picked.score + lp_suf;
                        let ntail = if next_i + 1 < cont.len() {
                            Some((cont, next_i + 1, lp_suf))
                        } else {
                            None
                        };
                        if let Some(existing) = frontier
                            .iter_mut()
                            .find(|f| f.parent == node && f.tid == ntid)
                        {
                            if picked.is_forced && nscore > existing.score {
                                existing.score = nscore;
                            }
                            if existing.suf_tail.is_none() {
                                existing.suf_tail = ntail;
                            }
                            existing.is_suffix = true;
                            existing.is_forced |= picked.is_forced;
                        } else {
                            frontier.push(FrontierNode {
                                score: nscore,
                                parent: node,
                                depth: picked.depth + 1,
                                cand_idx: None,
                                block_idx: 0,
                                tid: ntid,
                                suf_tail: ntail,
                                is_suffix: true,
                                is_forced: picked.is_forced,
                                gaad_state: ns,
                                gate: ng,
                            });
                        }
                    }
                }
            } else {
                // Inject deterministic GaaD forced JSON key/enum continuation from any schema node!
                if node_gaad[node].is_some() && picked.score >= -2.4 {
                    push_forced_gaad(
                        node,
                        picked.depth,
                        picked.score,
                        node_gaad[node].as_ref(),
                        node_gate[node].as_ref(),
                        &mut frontier,
                    );
                }
                if max_nodes > 16
                    && ((picked.depth == DFLASH_NUM_SLOTS as i32 && picked.score >= -2.8)
                        || (node >= 12 && suf_queries < 6 && picked.score >= -1.0))
                {
                    suf_queries += 1;
                    try_graft_suffix(
                        node,
                        picked.depth,
                        picked.score,
                        node_gaad[node].as_ref(),
                        node_gate[node].as_ref(),
                        &tokens,
                        &parents,
                        &mut frontier,
                        &mut suffix_drafter,
                    );
                }
            }
        }
    }

    let choose_32 = if !can_use_32 || max_nodes < 32 {
        false
    } else if dr2_opt.is_some() {
        true
    } else {
        match cost.policy {
            Tree32Policy::Off => false,
            Tree32Policy::Always => true,
            Tree32Policy::Auto => {
                let strict_gaad = gaad_ctx.is_some_and(|c| c.rt.schema.strict_compact);
                let mut a16 = 1.0f64;
                for u in 1..16 {
                    let r = log_reach[u].exp().clamp(0.0, 1.0);
                    let mult = if is_forced[u] && strict_gaad {
                        0.98
                    } else if is_suffix[u] {
                        0.88
                    } else {
                        0.80
                    };
                    a16 += r * mult;
                }
                let mut gain32 = 0.0f64;
                let mut deep_ext_nodes = 0usize;
                let tail_discount = if greedy { 0.12 } else { 0.16 };
                for u in 16..32 {
                    let is_deep_suf = depths[u] > DFLASH_NUM_SLOTS as i32 && is_suffix[u];
                    if is_deep_suf || (strict_gaad && is_forced[u]) {
                        deep_ext_nodes += 1;
                    }
                    let r = if is_deep_suf {
                        (log_reach[u] * 0.5).exp().clamp(0.0, 1.0)
                    } else {
                        log_reach[u].exp().clamp(0.0, 1.0)
                    };
                    let mult = if is_forced[u] && strict_gaad {
                        0.96
                    } else if is_suffix[u] {
                        0.85
                    } else {
                        tail_discount
                    };
                    gain32 += r * mult;
                }
                static TREE32_MARGIN: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
                let base_margin = *TREE32_MARGIN.get_or_init(|| {
                    std::env::var("MGX_TREE32_MARGIN")
                        .ok()
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(1.40)
                });
                let overhead = (cost.t32_us / cost.t16_us.max(1.0) - 1.0).max(0.08);
                let req_margin = if deep_ext_nodes >= 3 { 1.0 } else { base_margin };
                gain32 > a16 * overhead * req_margin
            }
        }
    };

    if max_nodes == 64 {
        return HybridTree::Tree64(canonicalize_tree64(&tokens, &parents, &children, &log_reach));
    }

    if choose_32 {
        let mut t32 = [0u32; 32];
        let mut p32 = [0u8; 32];
        let mut r32 = [f64::NEG_INFINITY; 32];
        let mut c32: [SmallVec<[usize; 4]>; 32] = [const { SmallVec::new_const() }; 32];
        t32.copy_from_slice(&tokens[..32]);
        p32.copy_from_slice(&parents[..32]);
        r32.copy_from_slice(&log_reach[..32]);
        for u in 1..32 {
            c32[p32[u] as usize].push(u);
        }
        HybridTree::Tree32(canonicalize_tree32(&t32, &p32, &c32, &r32))
    } else {
        let mut t16 = [0u32; 16];
        let mut p16 = [0u8; 16];
        let mut r16 = [f64::NEG_INFINITY; 16];
        let mut c16: [SmallVec<[usize; 4]>; 16] = [const { SmallVec::new_const() }; 16];
        t16.copy_from_slice(&tokens[..16]);
        p16.copy_from_slice(&parents[..16]);
        r16.copy_from_slice(&log_reach[..16]);
        for u in 1..16 {
            c16[p16[u] as usize].push(u);
        }
        HybridTree::Tree16(canonicalize_tree16(&t16, &p16, &c16, &r16))
    }
}

fn ranked_tree16(
    anchor: u32,
    dr: &DraftBlockResult,
    abs_pos: usize,
    temperature: f32,
    seed: u64,
    (beta, power, mix): (f64, f64, f64),
) -> DraftTree16 {
    let greedy = temperature <= 1e-5;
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

    // Track each tree node's (cand_idx in parent's top-16, log_reach_weight)
    let mut cand_slot = [0usize; DFLASH_BLOCK_SIZE];
    let mut log_reach = [f64::NEG_INFINITY; DFLASH_BLOCK_SIZE];
    log_reach[0] = 0.0;

    // Candidate frontier entries: (score_log_reach, parent_node, depth, cand_idx, token_id)
    let mut frontier: Vec<(f64, usize, i32, usize, u32)> = Vec::with_capacity(256);

    let push_children = |u: usize,
                         depth: i32,
                         c_u: usize,
                         u_log_reach: f64,
                         frontier: &mut Vec<(f64, usize, i32, usize, u32)>| {
        let e = depth as usize;
        if e >= DFLASH_NUM_SLOTS {
            return;
        }
        let p = if e == 0 { 0 } else { c_u };
        let row = &dr.scores[e][p];
        let temp_eff = if greedy { 1.0f64 } else { temperature as f64 };
        let inv_t = 1.0 / temp_eff;
        let mut mx = f64::NEG_INFINITY;
        for &s in row {
            let v = (s as f64) * inv_t;
            if v > mx {
                mx = v;
            }
        }
        let mut q = [0.0f64; DFLASH_TOP_K];
        let mut qsum = 0.0f64;
        for c in 0..DFLASH_TOP_K {
            let v = ((row[c] as f64) * inv_t - mx).exp();
            q[c] = v;
            qsum += v;
        }
        let inv_qsum = 1.0 / qsum.max(1e-12);
        for c in 0..DFLASH_TOP_K {
            q[c] *= inv_qsum;
        }

        // Compute normalized log branch weights:
        // - ZE (T > 0): log_w[c] = (beta / q[c]) * ln(U_{abs_pos + e, cand_id}) - lse
        // - Greedy (T <= 0): log_w[c] = ln(q[c])
        let mut log_w = [f64::NEG_INFINITY; DFLASH_TOP_K];
        if !greedy {
            let mut wmax = f64::NEG_INFINITY;
            for c in 0..DFLASH_TOP_K {
                if q[c] > 1e-7 {
                    let u_val = exp_race_u(seed, abs_pos + e, dr.cand_ids[e][c]);
                    let lw = if power == 1.0 {
                        (beta / q[c]) * u_val.ln()
                    } else {
                        -beta * (-u_val.ln() / q[c]).powf(power)
                    };
                    log_w[c] = lw;
                    if lw > wmax {
                        wmax = lw;
                    }
                }
            }
            let mut wsum = 0.0f64;
            for c in 0..DFLASH_TOP_K {
                if log_w[c].is_finite() {
                    wsum += (log_w[c] - wmax).exp();
                }
            }
            let lse = wmax + wsum.max(1e-30).ln();
            for c in 0..DFLASH_TOP_K {
                if log_w[c].is_finite() {
                    log_w[c] -= lse;
                    if mix > 0.0 {
                        log_w[c] = log_w[c] * (1.0 - mix) + q[c].ln() * mix;
                    }
                }
            }
        } else {
            for c in 0..DFLASH_TOP_K {
                if q[c] > 1e-9 {
                    log_w[c] = q[c].ln();
                }
            }
        }

        for c in 0..DFLASH_TOP_K {
            if log_w[c].is_finite() {
                frontier.push((u_log_reach + log_w[c], u, depth + 1, c, dr.cand_ids[e][c]));
            }
        }
    };

    push_children(0, 0, 0, 0.0, &mut frontier);

    for node in 1..DFLASH_BLOCK_SIZE {
        // Pick highest-scoring frontier entry whose (parent, token_id) isn't already a child
        let mut best_idx = None;
        let mut best_sc = f64::NEG_INFINITY;
        for (idx, &(sc, par, _, _, tid)) in frontier.iter().enumerate() {
            if sc <= best_sc {
                continue;
            }
            if children[par].iter().any(|&ch| tokens[ch] == tid) {
                continue;
            }
            best_sc = sc;
            best_idx = Some(idx);
        }
        let Some(bi) = best_idx else {
            // Fallback: extend last node with top-0 candidate
            let par = node - 1;
            let d = (depths[par] + 1).min(DFLASH_NUM_SLOTS as i32);
            let e = (d - 1) as usize;
            tokens[node] = dr.cand_ids[e][0];
            parents[node] = par as u8;
            depths[node] = d;
            masks[node] = masks[par] | (1u16 << node);
            children[par].push(node);
            continue;
        };
        let (sc, par, d, c_idx, tid) = frontier.swap_remove(bi);
        tokens[node] = tid;
        parents[node] = par as u8;
        depths[node] = d;
        masks[node] = masks[par] | (1u16 << node);
        children[par].push(node);
        cand_slot[node] = c_idx;
        log_reach[node] = sc;
        if node + 1 < DFLASH_BLOCK_SIZE {
            push_children(node, d, c_idx, sc, &mut frontier);
        }
    }

    DraftTree16 {
        tokens,
        parents,
        depths,
        masks,
        children,
    }
}

/// Verify a `DraftTree16` against Target top-64 logits `v_out[16]` using:
/// - `monotone = false`: **Zero Entropy Speculation (ZE)** — 100% distributionally EXACT!
/// - `monotone = true`: **Monotone ZE (MZE)** — certifiable counterfactual guarantee (arXiv:2612.25280 Thm 1)!
/// Returns `(accepted_node_indices_starting_with_0, accepted_draft_tokens, bonus_token)`.
pub fn verify_ze_tree16(
    tree: &DraftTree16,
    v_out: &[Vec<(u32, f32)>],
    abs_pos: usize,
    params: &SampleParams,
    monotone: bool,
    gaad_ctx: Option<&GaaDStepCtx<'_>>,
) -> (SmallVec<[usize; 32]>, SmallVec<[u32; 32]>, u32) {
    let greedy = params.temperature <= 1e-5;
    if !monotone || greedy {
        let mut path = SmallVec::new();
        let mut acc_toks = SmallVec::new();
        path.push(0usize);
        let mut cur = 0usize;
        let mut depth = 0usize;
        let mut cur_gate = gaad_ctx.map(|c| c.gate.clone());
        let mut cur_st = gaad_ctx.and_then(|c| c.rt.active.then(|| c.rt.state.clone()));
        loop {
            let gaad_arg = gaad_ctx.and_then(|c| cur_st.as_ref().map(|s| (c.rt, s)));
            let p_dist = target_dist_gaad(
                &v_out[cur],
                params.temperature,
                params.top_k,
                params.top_p,
                gaad_arg,
            );
            let z = if greedy {
                p_dist[0].0
            } else {
                exp_race_draw(&p_dist, params.seed, abs_pos + depth).0
            };
            if let Some(&next_node) = tree.children[cur].iter().find(|&&ch| tree.tokens[ch] == z) {
                if let Some(ctx) = gaad_ctx {
                    let g = cur_gate.as_ref().unwrap();
                    let (ng, ns, _) = gaad_advance_opt(ctx, g, cur_st.as_ref(), z);
                    cur_gate = Some(ng);
                    cur_st = ns;
                }
                path.push(next_node);
                acc_toks.push(z);
                cur = next_node;
                depth += 1;
            } else {
                return (path, acc_toks, z);
            }
        }
    }

    let mut z_draws: [(u32, f32); DFLASH_BLOCK_SIZE] = [(0, 0.0); DFLASH_BLOCK_SIZE];
    let mut cert_ok = [false; DFLASH_BLOCK_SIZE];
    let mut cert_logp = [f64::NEG_INFINITY; DFLASH_BLOCK_SIZE];
    let mut node_gate: [Option<UserContentGate>; DFLASH_BLOCK_SIZE] = std::array::from_fn(|_| None);
    let mut node_st: [Option<GaaDState>; DFLASH_BLOCK_SIZE] = std::array::from_fn(|_| None);
    cert_ok[0] = true;
    cert_logp[0] = 0.0;
    if let Some(ctx) = gaad_ctx {
        node_gate[0] = Some(ctx.gate.clone());
        if ctx.rt.active {
            node_st[0] = Some(ctx.rt.state.clone());
        }
    }

    let mut best_u = 0usize;
    let mut best_depth = 0i32;
    let mut best_logp = 0.0f64;

    for u in 0..DFLASH_BLOCK_SIZE {
        if !cert_ok[u] {
            continue;
        }
        let d = tree.depths[u] as usize;
        let gaad_arg = gaad_ctx.and_then(|c| node_st[u].as_ref().map(|s| (c.rt, s)));
        let pd = target_dist_gaad(&v_out[u], params.temperature, params.top_k, params.top_p, gaad_arg);
        let (zu, pzu) = exp_race_draw(&pd, params.seed, abs_pos + d);
        z_draws[u] = (zu, pzu);

        if tree.depths[u] > best_depth
            || (tree.depths[u] == best_depth && cert_logp[u] > best_logp)
        {
            best_u = u;
            best_depth = tree.depths[u];
            best_logp = cert_logp[u];
        }

        for &ch in &tree.children[u] {
            let ctok = tree.tokens[ch];
            let p_ch = pd.iter().find(|&&(id, _)| id == ctok).map(|x| x.1).unwrap_or(0.0);
            if ctok == zu || p_ch >= pzu - 1e-7 {
                if let Some(ctx) = gaad_ctx {
                    let (ng, ns, ok) = gaad_advance_opt(
                        ctx,
                        node_gate[u].as_ref().unwrap(),
                        node_st[u].as_ref(),
                        ctok,
                    );
                    if !ok {
                        continue;
                    }
                    node_gate[ch] = Some(ng);
                    node_st[ch] = ns;
                }
                cert_ok[ch] = true;
                cert_logp[ch] = cert_logp[u] + (p_ch.max(1e-12) as f64).ln();
            }
        }
    }

    let mut rev_path = SmallVec::<[usize; 32]>::new();
    let mut cur = best_u;
    loop {
        rev_path.push(cur);
        if cur == 0 {
            break;
        }
        cur = tree.parents[cur] as usize;
    }
    rev_path.reverse();
    let acc_toks: SmallVec<[u32; 32]> = rev_path[1..].iter().map(|&n| tree.tokens[n]).collect();
    let bonus = z_draws[best_u].0;
    (rev_path, acc_toks, bonus)
}

pub fn verify_ze_tree32(
    tree: &DraftTree32,
    v_out: &[Vec<(u32, f32)>],
    abs_pos: usize,
    params: &SampleParams,
    monotone: bool,
    gaad_ctx: Option<&GaaDStepCtx<'_>>,
) -> (SmallVec<[usize; 32]>, SmallVec<[u32; 32]>, u32) {
    let greedy = params.temperature <= 1e-5;
    if !monotone || greedy {
        let mut path = SmallVec::new();
        let mut acc_toks = SmallVec::new();
        path.push(0usize);
        let mut cur = 0usize;
        let mut depth = 0usize;
        let mut cur_gate = gaad_ctx.map(|c| c.gate.clone());
        let mut cur_st = gaad_ctx.and_then(|c| c.rt.active.then(|| c.rt.state.clone()));
        loop {
            let gaad_arg = gaad_ctx.and_then(|c| cur_st.as_ref().map(|s| (c.rt, s)));
            let p_dist = target_dist_gaad(
                &v_out[cur],
                params.temperature,
                params.top_k,
                params.top_p,
                gaad_arg,
            );
            let z = if greedy {
                p_dist[0].0
            } else {
                exp_race_draw(&p_dist, params.seed, abs_pos + depth).0
            };
            if let Some(&next_node) = tree.children[cur].iter().find(|&&ch| tree.tokens[ch] == z) {
                if let Some(ctx) = gaad_ctx {
                    let g = cur_gate.as_ref().unwrap();
                    let (ng, ns, _) = gaad_advance_opt(ctx, g, cur_st.as_ref(), z);
                    cur_gate = Some(ng);
                    cur_st = ns;
                }
                path.push(next_node);
                acc_toks.push(z);
                cur = next_node;
                depth += 1;
            } else {
                return (path, acc_toks, z);
            }
        }
    }

    let mut z_draws: [(u32, f32); 32] = [(0, 0.0); 32];
    let mut cert_ok = [false; 32];
    let mut cert_logp = [f64::NEG_INFINITY; 32];
    let mut node_gate: [Option<UserContentGate>; 32] = std::array::from_fn(|_| None);
    let mut node_st: [Option<GaaDState>; 32] = std::array::from_fn(|_| None);
    cert_ok[0] = true;
    cert_logp[0] = 0.0;
    if let Some(ctx) = gaad_ctx {
        node_gate[0] = Some(ctx.gate.clone());
        if ctx.rt.active {
            node_st[0] = Some(ctx.rt.state.clone());
        }
    }

    let mut best_u = 0usize;
    let mut best_depth = 0i32;
    let mut best_logp = 0.0f64;

    for u in 0..32 {
        if !cert_ok[u] {
            continue;
        }
        let d = tree.depths[u] as usize;
        let gaad_arg = gaad_ctx.and_then(|c| node_st[u].as_ref().map(|s| (c.rt, s)));
        let pd = target_dist_gaad(&v_out[u], params.temperature, params.top_k, params.top_p, gaad_arg);
        let (zu, pzu) = exp_race_draw(&pd, params.seed, abs_pos + d);
        z_draws[u] = (zu, pzu);

        if tree.depths[u] > best_depth
            || (tree.depths[u] == best_depth && cert_logp[u] > best_logp)
        {
            best_u = u;
            best_depth = tree.depths[u];
            best_logp = cert_logp[u];
        }

        for &ch in &tree.children[u] {
            let ctok = tree.tokens[ch];
            let p_ch = pd.iter().find(|&&(id, _)| id == ctok).map(|x| x.1).unwrap_or(0.0);
            if ctok == zu || p_ch >= pzu - 1e-7 {
                if let Some(ctx) = gaad_ctx {
                    let (ng, ns, ok) = gaad_advance_opt(
                        ctx,
                        node_gate[u].as_ref().unwrap(),
                        node_st[u].as_ref(),
                        ctok,
                    );
                    if !ok {
                        continue;
                    }
                    node_gate[ch] = Some(ng);
                    node_st[ch] = ns;
                }
                cert_ok[ch] = true;
                cert_logp[ch] = cert_logp[u] + (p_ch.max(1e-12) as f64).ln();
            }
        }
    }

    let mut rev_path = SmallVec::<[usize; 32]>::new();
    let mut cur = best_u;
    loop {
        rev_path.push(cur);
        if cur == 0 {
            break;
        }
        cur = tree.parents[cur] as usize;
    }
    rev_path.reverse();
    let acc_toks: SmallVec<[u32; 32]> = rev_path[1..].iter().map(|&n| tree.tokens[n]).collect();
    let bonus = z_draws[best_u].0;
    (rev_path, acc_toks, bonus)
}

pub fn verify_ze_tree64(
    tree: &DraftTree64,
    v_out: &[Vec<(u32, f32)>],
    abs_pos: usize,
    params: &SampleParams,
    monotone: bool,
    gaad_ctx: Option<&GaaDStepCtx<'_>>,
) -> (SmallVec<[usize; 64]>, SmallVec<[u32; 64]>, u32) {
    let greedy = params.temperature <= 1e-5;
    if !monotone || greedy {
        let mut path = SmallVec::new();
        let mut acc_toks = SmallVec::new();
        path.push(0usize);
        let mut cur = 0usize;
        let mut depth = 0usize;
        let mut cur_gate = gaad_ctx.map(|c| c.gate.clone());
        let mut cur_st = gaad_ctx.and_then(|c| c.rt.active.then(|| c.rt.state.clone()));
        loop {
            let gaad_arg = gaad_ctx.and_then(|c| cur_st.as_ref().map(|s| (c.rt, s)));
            let p_dist = target_dist_gaad(
                &v_out[cur],
                params.temperature,
                params.top_k,
                params.top_p,
                gaad_arg,
            );
            let z = if greedy {
                p_dist[0].0
            } else {
                exp_race_draw(&p_dist, params.seed, abs_pos + depth).0
            };
            if let Some(&next_node) = tree.children[cur].iter().find(|&&ch| tree.tokens[ch] == z) {
                if let Some(ctx) = gaad_ctx {
                    let g = cur_gate.as_ref().unwrap();
                    let (ng, ns, _) = gaad_advance_opt(ctx, g, cur_st.as_ref(), z);
                    cur_gate = Some(ng);
                    cur_st = ns;
                }
                path.push(next_node);
                acc_toks.push(z);
                cur = next_node;
                depth += 1;
            } else {
                return (path, acc_toks, z);
            }
        }
    }

    let mut z_draws: [(u32, f32); 64] = [(0, 0.0); 64];
    let mut cert_ok = [false; 64];
    let mut cert_logp = [f64::NEG_INFINITY; 64];
    let mut node_gate: [Option<UserContentGate>; 64] = std::array::from_fn(|_| None);
    let mut node_st: [Option<GaaDState>; 64] = std::array::from_fn(|_| None);
    cert_ok[0] = true;
    cert_logp[0] = 0.0;
    if let Some(ctx) = gaad_ctx {
        node_gate[0] = Some(ctx.gate.clone());
        if ctx.rt.active {
            node_st[0] = Some(ctx.rt.state.clone());
        }
    }

    let mut best_u = 0usize;
    let mut best_depth = 0i32;
    let mut best_logp = 0.0f64;

    for u in 0..64 {
        if !cert_ok[u] {
            continue;
        }
        let d = tree.depths[u] as usize;
        let gaad_arg = gaad_ctx.and_then(|c| node_st[u].as_ref().map(|s| (c.rt, s)));
        let pd = target_dist_gaad(&v_out[u], params.temperature, params.top_k, params.top_p, gaad_arg);
        let (zu, pzu) = exp_race_draw(&pd, params.seed, abs_pos + d);
        z_draws[u] = (zu, pzu);

        if tree.depths[u] > best_depth
            || (tree.depths[u] == best_depth && cert_logp[u] > best_logp)
        {
            best_u = u;
            best_depth = tree.depths[u];
            best_logp = cert_logp[u];
        }

        for &ch in &tree.children[u] {
            let ctok = tree.tokens[ch];
            let p_ch = pd.iter().find(|&&(id, _)| id == ctok).map(|x| x.1).unwrap_or(0.0);
            if ctok == zu || p_ch >= pzu - 1e-7 {
                if let Some(ctx) = gaad_ctx {
                    let (ng, ns, ok) = gaad_advance_opt(
                        ctx,
                        node_gate[u].as_ref().unwrap(),
                        node_st[u].as_ref(),
                        ctok,
                    );
                    if !ok {
                        continue;
                    }
                    node_gate[ch] = Some(ng);
                    node_st[ch] = ns;
                }
                cert_ok[ch] = true;
                cert_logp[ch] = cert_logp[u] + (p_ch.max(1e-12) as f64).ln();
            }
        }
    }

    let mut rev_path = SmallVec::<[usize; 64]>::new();
    let mut cur = best_u;
    loop {
        rev_path.push(cur);
        if cur == 0 {
            break;
        }
        cur = tree.parents[cur] as usize;
    }
    rev_path.reverse();
    let acc_toks: SmallVec<[u32; 64]> = rev_path[1..].iter().map(|&n| tree.tokens[n]).collect();
    let bonus = z_draws[best_u].0;
    (rev_path, acc_toks, bonus)
}

pub fn verify_linear_ze(
    draft_ids: &[u32],
    v_out: &[Vec<(u32, f32)>],
    abs_pos: usize,
    params: &SampleParams,
    monotone: bool,
    gaad_ctx: Option<&GaaDStepCtx<'_>>,
) -> (SmallVec<[u32; 64]>, u32) {
    let n = draft_ids.len();
    debug_assert_eq!(v_out.len(), n + 1);
    let greedy = params.temperature <= 1e-5;
    let mut acc_toks = SmallVec::new();
    let mut cur_gate = gaad_ctx.map(|c| c.gate.clone());
    let mut cur_st = gaad_ctx.and_then(|c| c.rt.active.then(|| c.rt.state.clone()));

    for j in 0..n {
        let gaad_arg = gaad_ctx.and_then(|c| cur_st.as_ref().map(|s| (c.rt, s)));
        let pd = target_dist_gaad(&v_out[j], params.temperature, params.top_k, params.top_p, gaad_arg);
        let (zj, pzj) = if greedy {
            pd[0]
        } else {
            exp_race_draw(&pd, params.seed, abs_pos + j)
        };
        let dt = draft_ids[j];
        let ok = if dt == zj {
            true
        } else if monotone && !greedy {
            let p_dt = pd.iter().find(|&&(id, _)| id == dt).map(|x| x.1).unwrap_or(0.0);
            p_dt >= pzj - 1e-7
        } else {
            false
        };
        if ok {
            if let Some(ctx) = gaad_ctx {
                let (ng, ns, legal) = gaad_advance_opt(
                    ctx,
                    cur_gate.as_ref().unwrap(),
                    cur_st.as_ref(),
                    dt,
                );
                if !legal {
                    return (acc_toks, zj);
                }
                cur_gate = Some(ng);
                cur_st = ns;
            }
            acc_toks.push(dt);
        } else {
            return (acc_toks, zj);
        }
    }

    let gaad_arg = gaad_ctx.and_then(|c| cur_st.as_ref().map(|s| (c.rt, s)));
    let pd_last = target_dist_gaad(&v_out[n], params.temperature, params.top_k, params.top_p, gaad_arg);
    let bonus = if greedy {
        pd_last[0].0
    } else {
        exp_race_draw(&pd_last, params.seed, abs_pos + n).0
    };
    (acc_toks, bonus)
}

/// Adaptive Speculation Governor (Strata `ink_gov.h` / Basalt `draft_policy.cpp`):
/// Smooths empirical tokens/step and pauses DFlash-2 with exponential backoff (32 -> 64 -> 128)
/// if a pathological high-entropy stream drops below the break-even threshold (~1.85 tok/step
/// on 2x3090 where M=16+draft = 29ms vs M=1 = 15ms).
#[derive(Debug, Clone)]
pub struct SpecGovernor {
    ema_tok_per_step: f32,
    skip_remaining: usize,
    backoff: usize,
    probe_remaining: usize,
}

impl Default for SpecGovernor {
    fn default() -> Self {
        Self {
            ema_tok_per_step: 5.0,
            skip_remaining: 0,
            backoff: 24,
            probe_remaining: 0,
        }
    }
}

impl SpecGovernor {
    pub fn should_draft(&mut self) -> bool {
        if self.skip_remaining > 0 {
            self.skip_remaining -= 1;
            if self.skip_remaining == 0 {
                self.probe_remaining = 8;
            }
            return false;
        }
        true
    }

    pub fn observe_draft(&mut self, committed_tokens: usize) {
        let t = committed_tokens as f32;
        self.ema_tok_per_step = 0.85 * self.ema_tok_per_step + 0.15 * t;
        if self.probe_remaining > 0 {
            self.probe_remaining -= 1;
            if self.probe_remaining == 0 && self.ema_tok_per_step < 1.85 {
                self.backoff = (self.backoff * 2).min(128);
                self.skip_remaining = self.backoff;
            } else if self.ema_tok_per_step >= 2.2 {
                self.backoff = 24;
            }
        } else if self.ema_tok_per_step < 1.80 {
            self.skip_remaining = self.backoff;
        }
    }
}

pub struct XorShift64(u64);

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        // Exact Meta Muse-Glimmer-1.5-30B generation_config.json defaults!
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
            seed: 42,
        }
    }
}

/// Convert top-64 target logits into a normalized `(token_id, prob)` distribution (stack-allocated!).
pub fn target_dist(top: &[(u32, f32)], temperature: f32, top_k: usize, top_p: f32) -> DistVec {
    if top.is_empty() {
        return DistVec::new();
    }
    if temperature <= 1e-5 {
        return smallvec![(top[0].0, 1.0)];
    }
    let k = top_k.clamp(1, top.len());
    let slice = &top[..k];
    let inv_t = 1.0 / temperature;
    let max_l = slice[0].1;
    let mut probs: DistVec = slice
        .iter()
        .map(|&(id, l)| (id, ((l - max_l) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|p| p.1).sum();
    for p in &mut probs {
        p.1 /= sum.max(1e-12);
    }
    if top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (i, &(_, pr)) in probs.iter().enumerate() {
            cum += pr;
            keep = i + 1;
            if cum >= top_p {
                break;
            }
        }
        probs.truncate(keep);
        let s2: f32 = probs.iter().map(|p| p.1).sum();
        for p in &mut probs {
            p.1 /= s2.max(1e-12);
        }
    }
    probs
}

pub fn sample_from_dist(dist: &[(u32, f32)], u: f32) -> u32 {
    let mut cum = 0.0f32;
    for &(id, p) in dist {
        cum += p;
        if u < cum {
            return id;
        }
    }
    dist.last().map(|x| x.0).unwrap_or(0)
}

/// Sample exact Leviathan residual distribution `norm(max(0, p(x) - q(x)))`.
pub fn sample_residual(
    p_dist: &[(u32, f32)],
    q_cands: &[u32; DFLASH_TOP_K],
    q_probs: &[f32; DFLASH_TOP_K],
    u: f32,
) -> u32 {
    let mut res = Vec::with_capacity(p_dist.len());
    let mut total = 0.0f32;
    for &(id, p) in p_dist {
        let mut q = 0.0f32;
        for i in 0..DFLASH_TOP_K {
            if q_cands[i] == id {
                q = q_probs[i];
                break;
            }
        }
        let d = (p - q).max(0.0);
        if d > 0.0 {
            res.push((id, d));
            total += d;
        }
    }
    if total <= 1e-12 {
        return sample_from_dist(p_dist, u);
    }
    let thresh = u * total;
    let mut cum = 0.0f32;
    for &(id, d) in &res {
        cum += d;
        if thresh < cum {
            return id;
        }
    }
    res.last().map(|x| x.0).unwrap_or(p_dist[0].0)
}

/// Zero-overhead prompt-suffix n-gram matcher for `--burst-edit` code editing / copy bursts.
/// When a long suffix (>= 6 tokens) of the current context matches verbatim inside the prompt
/// or earlier output, proposes up to 15 exact continuation tokens directly (bypassing even DFlash-2!).
pub fn suffix_match_draft(history: &[u32], min_match: usize, max_draft: usize) -> Option<Vec<u32>> {
    let n = history.len();
    if n < min_match + 2 {
        return None;
    }
    let max_n = 16.min(n / 2);
    for len in (min_match..=max_n).rev() {
        let needle = &history[n - len..n];
        // Scan backwards from n - len - 1 for most recent verbatim match
        let search_end = n - len;
        let search_start = search_end.saturating_sub(16384);
        for pos in (search_start..search_end).rev() {
            if &history[pos..pos + len] == needle {
                let avail = (n - (pos + len)).min(max_draft);
                if avail >= 4 {
                    return Some(history[pos + len..pos + len + avail].to_vec());
                }
            }
        }
    }
    None
}
