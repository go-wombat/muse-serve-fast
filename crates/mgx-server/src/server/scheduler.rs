//! Dedicated GPU worker thread, continuous `B=1..4` batching scheduler, and DFlash-2 decode loops.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use mgx_core::chat::{
    StreamSegmentParser, TOK_EOM, TOK_EOS, TOK_EOT, TOK_IMAGE_END, TOK_IMAGE_START, TOK_MESSAGE,
    TOK_PATCH, TOK_START,
};
use mgx_core::vision::{image_prefix_tag, EncodedImage};
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};
use tokio::sync::mpsc;

use crate::backend::{
    MgxEngine, DFLASH_BLOCK_SIZE, DFLASH_NUM_SLOTS, DFLASH_TOP_K,
};
use crate::gaad::{GaaDRuntime, VocabBytes};
use crate::sampling::{
    build_hybrid_tree, chain_thresh_for_mode, collect_rejected_branch, exp_race_draw,
    peek_block1_leaf15, sample_from_dist, sample_residual, target_dist, target_dist_gaad,
    verify_linear_ze, verify_ze_tree16, verify_ze_tree32, verify_ze_tree64, DraftTree16,
    GaaDStepCtx, HybridTree, SpecGovernor, SpecMode, Tree32Policy, TreeCostTracker,
    XorShift64,
};
use crate::suffix::{linear_draft_tree16, SuffixDrafterV5};

use super::prefix_cache::{
    clamp_prefix_boundary, common_prefix_len, PrefixCache, PREFIX_CACHE_MAX_LEN,
};
use super::{GenJob, LiveStats, StreamEvent};

struct ActiveSeq<'a> {
    job: GenJob,
    prompt_len: usize,
    prefix_used: usize,
    prefill_ms: f64,
    t_dec0: Instant,
    max_tok: usize,
    pos: usize,
    anchor: u32,
    rng: XorShift64,
    gaad: Option<GaaDRuntime>,
    parser: StreamSegmentParser,
    decoder: Box<dyn FnMut(u32) -> Result<Option<String>> + 'a>,
    acc_content: String,
    completion_tokens: usize,
    reasoning_tokens: usize,
    reasoning_capped: bool,
    n_steps: usize,
    tool_call_count: usize,
    finish_reason: &'static str,
    stopped: bool,
    had_error: bool,
    history: Vec<u32>,
    suffix_drafter: SuffixDrafterV5,
    gov: SpecGovernor,
    adaptive: Option<crate::sampling::AdaptiveZe>,
    cost_tracker: TreeCostTracker,
    chain_thresh: f64,
}

impl<'a> ActiveSeq<'a> {
    fn is_done(&self, has_dflash2: bool, ctx_lim: usize) -> bool {
        let min_room = if has_dflash2 { DFLASH_BLOCK_SIZE } else { 1 };
        self.stopped
            || self.job.tx.is_closed()
            || self.completion_tokens >= self.max_tok
            || self.pos + min_room >= ctx_lim
    }

    fn emit_token(&mut self, tid: u32) -> bool {
        if self.job.tx.is_closed() {
            self.finish_reason = "cancelled";
            return true;
        }
        let is_end = tid == TOK_EOS || tid == TOK_EOT;
        let mut should_stop = false;
        let piece_opt = if is_end {
            Some(String::new())
        } else {
            match (self.decoder)(tid) {
                Ok(Some(text)) => Some(text),
                Ok(None) => None,
                Err(e) => {
                    let _ = self.job.tx.send(StreamEvent::Error(e.to_string()));
                    self.had_error = true;
                    should_stop = true;
                    None
                }
            }
        };
        if let Some(piece) = piece_opt {
            let d = self.parser.push(tid, &piece);
            if self.parser.is_reasoning() && tid < 200000 {
                self.reasoning_tokens += 1;
            }
            if let Some(ref mut g) = self.gaad {
                g.on_committed_token(tid, self.parser.in_user_content());
            }
            if !d.content.is_empty() {
                self.acc_content.push_str(&d.content);
            }
            if !d.reasoning.is_empty() || !d.content.is_empty() {
                if self
                    .job
                    .tx
                    .send(StreamEvent::Delta {
                        reasoning: d.reasoning,
                        content: d.content,
                    })
                    .is_err()
                {
                    self.finish_reason = "cancelled";
                    should_stop = true;
                }
            }
            if !should_stop {
                for tc in d.tool_calls {
                    let idx = self.tool_call_count;
                    self.tool_call_count += 1;
                    if self
                        .job
                        .tx
                        .send(StreamEvent::ToolCall {
                            index: idx,
                            id: tc.id,
                            name: tc.name,
                            arguments: tc.arguments,
                        })
                        .is_err()
                    {
                        self.finish_reason = "cancelled";
                        should_stop = true;
                        break;
                    }
                }
            }
            if !should_stop && is_end {
                self.finish_reason = if self.tool_call_count > 0 {
                    "tool_calls"
                } else {
                    "stop"
                };
                should_stop = true;
            }
            if !should_stop {
                for s in &self.job.stop {
                    if !s.is_empty() && self.acc_content.ends_with(s) {
                        self.finish_reason = if self.tool_call_count > 0 {
                            "tool_calls"
                        } else {
                            "stop"
                        };
                        should_stop = true;
                        break;
                    }
                }
            }
        } else if !should_stop {
            if self.parser.is_reasoning() && tid < 200000 {
                self.reasoning_tokens += 1;
            }
            if let Some(ref mut g) = self.gaad {
                if self.parser.in_user_content() {
                    g.on_committed_token(tid, true);
                }
            }
        }
        should_stop
    }

    fn finish(self, slot_cached: &mut Vec<u32>, stats: &Arc<Mutex<LiveStats>>) {
        *slot_cached = self.history;
        if self.had_error || self.job.tx.is_closed() {
            return;
        }
        let decode_ms = self.t_dec0.elapsed().as_secs_f64() * 1e3;
        let avg_tok_per_step = if self.n_steps > 0 {
            self.completion_tokens as f64 / self.n_steps as f64
        } else {
            1.0
        };
        if let Ok(mut st) = stats.lock() {
            st.decoded_tokens = self.completion_tokens;
            st.decode_tok_per_sec = self.completion_tokens as f64 / (decode_ms / 1e3).max(1e-6);
            st.avg_tok_per_step = avg_tok_per_step;
            st.total_tokens_served += self.completion_tokens;
        }
        let _ = self.job.tx.send(StreamEvent::Done {
            prompt_tokens: self.prompt_len,
            cached_tokens: self.prefix_used,
            completion_tokens: self.completion_tokens,
            prefill_ms: self.prefill_ms,
            decode_ms,
            avg_tok_per_step,
            finish_reason: self.finish_reason,
        });
    }
}

const MAX_BATCH_SLOTS: usize = 4;

fn can_run_concurrent_multi(
    eng: &MgxEngine,
    spec_mode: SpecMode,
    active: &[Option<ActiveSeq<'_>>; MAX_BATCH_SLOTS],
    incoming: &GenJob,
) -> bool {
    if eng.batch_slots() < 2 || !eng.has_dflash2() || spec_mode == SpecMode::Linear {
        return false;
    }
    if !incoming.images.is_empty() {
        return false;
    }
    let lim = eng.slot_max_ctx();
    if incoming.prompt_ids.len() + 64 >= lim {
        return false;
    }
    active
        .iter()
        .flatten()
        .all(|other| other.pos + 64 < lim)
}

fn pick_best_free_slot(
    n_slots: usize,
    active: &[Option<ActiveSeq<'_>>; MAX_BATCH_SLOTS],
    slot_cached: &[Vec<u32>; MAX_BATCH_SLOTS],
    prompt_ids: &[u32],
) -> Option<usize> {
    let max_rollback: usize = if cfg!(feature = "metal") { 2048 } else { 512 };
    let mut best_slot = None;
    let mut best_score = 0usize;
    for s in 0..n_slots {
        if active[s].is_some() {
            continue;
        }
        let c = common_prefix_len(&slot_cached[s], prompt_ids)
            .min(prompt_ids.len().saturating_sub(1));
        let rb = slot_cached[s].len().saturating_sub(c);
        let usable = if c > 0 && rb <= max_rollback { c } else { 0 };
        if best_slot.is_none() || usable > best_score {
            best_slot = Some(s);
            best_score = usable;
        }
    }
    best_slot
}

/// Spawn the dedicated OS thread owning `MgxEngine` (CUDA contexts are thread-affine).
/// Supports Multi-Prefix LRU Host-RAM KV Cache + True `B in 1..=4` Continuous Batching
/// with single-pass Batched DFlash-2 (`M=32/48/64`) & overlapped multi-slot DFlash commit!
pub(super) fn spawn_engine_worker(
    mut eng: MgxEngine,
    tok: Arc<Tokenizer>,
    vocab: Arc<VocabBytes>,
    burst_edit: bool,
    spec_mode: SpecMode,
    stats: Arc<Mutex<LiveStats>>,
) -> mpsc::UnboundedSender<GenJob> {
    let (tx, mut rx) = mpsc::unbounded_channel::<GenJob>();
    std::thread::spawn(move || {
        let n_slots = eng.batch_slots().clamp(1, MAX_BATCH_SLOTS);
        let mut slot_cached: [Vec<u32>; MAX_BATCH_SLOTS] =
            [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut prefix_cache = PrefixCache::default();
        let mut active: [Option<ActiveSeq<'_>>; MAX_BATCH_SLOTS] = [None, None, None, None];
        let mut pending: Option<GenJob> = None;
        let has_dflash2 = eng.has_dflash2();

        loop {
            let n_active = active[..n_slots].iter().filter(|s| s.is_some()).count();

            // 1. When completely idle, block on next incoming job (or pull pending).
            if n_active == 0 {
                if let Ok(mut st) = stats.lock() {
                    st.state = "idle";
                    st.active_slots = 0;
                    st.prefix_cache_entries = prefix_cache.entries.len();
                }
                let job = match pending.take() {
                    Some(j) => j,
                    None => match rx.blocking_recv() {
                        Some(j) => j,
                        None => break,
                    },
                };
                if job.tx.is_closed() {
                    continue;
                }
                match admit_job_into_slot(
                    0,
                    &mut eng,
                    &tok,
                    &vocab,
                    burst_edit,
                    spec_mode,
                    &mut slot_cached[0],
                    &mut prefix_cache,
                    &stats,
                    job,
                ) {
                    Ok(seq) => {
                        if seq.is_done(has_dflash2, eng.max_ctx) {
                            let over_half = seq.history.len() > eng.slot_max_ctx();
                            seq.finish(&mut slot_cached[0], &stats);
                            if over_half {
                                for sc in &mut slot_cached[1..n_slots] {
                                    sc.clear();
                                }
                            }
                        } else {
                            active[0] = Some(seq);
                        }
                    }
                    Err((job, e)) => {
                        let _ = job.tx.send(StreamEvent::Error(format!("{e:#}")));
                    }
                }
                continue;
            }

            // 2. Continuous-batching admission: fill ALL free slots (up to `n_slots`) immediately!
            while active[..n_slots].iter().any(|s| s.is_none()) {
                let next_job = match pending.take() {
                    Some(j) => j,
                    None => match rx.try_recv() {
                        Ok(j) => j,
                        Err(_) => break,
                    },
                };
                if next_job.tx.is_closed() {
                    continue;
                }
                if !can_run_concurrent_multi(&eng, spec_mode, &active, &next_job) {
                    pending = Some(next_job);
                    break;
                }
                let Some(slot) = pick_best_free_slot(n_slots, &active, &slot_cached, &next_job.prompt_ids) else {
                    pending = Some(next_job);
                    break;
                };
                match admit_job_into_slot(
                    slot,
                    &mut eng,
                    &tok,
                    &vocab,
                    burst_edit,
                    spec_mode,
                    &mut slot_cached[slot],
                    &mut prefix_cache,
                    &stats,
                    next_job,
                ) {
                    Ok(seq) => {
                        let lim = if slot == 0 { eng.max_ctx } else { eng.slot_max_ctx() };
                        if seq.is_done(has_dflash2, lim) {
                            seq.finish(&mut slot_cached[slot], &stats);
                        } else {
                            active[slot] = Some(seq);
                        }
                    }
                    Err((job, e)) => {
                        let _ = job.tx.send(StreamEvent::Error(format!("{e:#}")));
                    }
                }
            }

            // 2b. Immediately evict any slot whose HTTP client disconnected before launching GPU work!
            for slot in 0..n_slots {
                if active[slot]
                    .as_ref()
                    .is_some_and(|s| s.job.tx.is_closed())
                {
                    let mut seq = active[slot].take().unwrap();
                    seq.finish_reason = "cancelled";
                    let over_half = slot == 0 && seq.history.len() > eng.slot_max_ctx();
                    seq.finish(&mut slot_cached[slot], &stats);
                    if over_half {
                        for sc in &mut slot_cached[1..n_slots] {
                            sc.clear();
                        }
                    }
                }
            }

            // 3. Step active request(s): packed B in {2,3,4} M=32/48/64 CUDA Graph OR full-speed B=1 solo!
            let active_ids: smallvec::SmallVec<[usize; MAX_BATCH_SLOTS]> = (0..n_slots)
                .filter(|&s| active[s].is_some())
                .collect();

            match active_ids.len() {
                0 => {}
                1 => {
                    let slot = active_ids[0];
                    if let Ok(mut st) = stats.lock() {
                        st.state = "decode";
                        st.active_slots = 1;
                        st.prefix_cache_entries = prefix_cache.entries.len();
                    }
                    let seq = active[slot].as_mut().unwrap();
                    let res = if slot == 0 {
                        step_slot0_solo(&mut eng, burst_edit, spec_mode, seq)
                    } else {
                        step_slot_n_solo(slot, &mut eng, burst_edit, spec_mode, seq)
                    }
                    .and_then(|()| maybe_cap_reasoning(slot, &mut eng, &tok, spec_mode, seq));
                    if let Err(e) = res {
                        let _ = seq.job.tx.send(StreamEvent::Error(format!("{e:#}")));
                        seq.had_error = true;
                        seq.stopped = true;
                    }
                }
                b => {
                    let slot_lim = eng.slot_max_ctx();
                    // Guard non-zero slots from overflowing their slice; hold slot 0 if near slot_lim.
                    let mut drained_limit = false;
                    for &s in &active_ids {
                        if s > 0 && active[s].as_ref().unwrap().pos + DFLASH_BLOCK_SIZE >= slot_lim {
                            let seq = active[s].as_mut().unwrap();
                            seq.finish_reason = "length";
                            seq.stopped = true;
                            drained_limit = true;
                        }
                    }
                    if !drained_limit {
                        let step_ids: smallvec::SmallVec<[usize; MAX_BATCH_SLOTS]> =
                            if active[0].as_ref().is_some_and(|s0| s0.pos + DFLASH_BLOCK_SIZE >= slot_lim) {
                                active_ids.iter().copied().filter(|&s| s != 0).collect()
                            } else {
                                active_ids.clone()
                            };
                        if step_ids.len() == 1 {
                            let s = step_ids[0];
                            let seq = active[s].as_mut().unwrap();
                            if let Err(e) = step_slot_n_solo(s, &mut eng, burst_edit, spec_mode, seq)
                                .and_then(|()| maybe_cap_reasoning(s, &mut eng, &tok, spec_mode, seq))
                            {
                                let _ = seq.job.tx.send(StreamEvent::Error(format!("{e:#}")));
                                seq.had_error = true;
                                seq.stopped = true;
                            }
                        } else if step_ids.len() >= 2 {
                            let sb = step_ids.len();
                            if let Ok(mut st) = stats.lock() {
                                st.state = match sb {
                                    2 => "decode(B=2)",
                                    3 => "decode(B=3)",
                                    _ => "decode(B=4)",
                                };
                                st.active_slots = sb;
                                match sb {
                                    2 => st.batch2_steps += 1,
                                    3 => st.batch3_steps += 1,
                                    _ => st.batch4_steps += 1,
                                }
                                st.prefix_cache_entries = prefix_cache.entries.len();
                            }
                            if let Err(e) = step_batch_n(&mut eng, burst_edit, spec_mode, &mut active, &step_ids) {
                                let msg = format!("{e:#}");
                                for &s in &step_ids {
                                    if let Some(seq) = active[s].as_mut() {
                                        let _ = seq.job.tx.send(StreamEvent::Error(msg.clone()));
                                        seq.had_error = true;
                                        seq.stopped = true;
                                    }
                                }
                            } else {
                                for &s in &step_ids {
                                    if let Some(seq) = active[s].as_mut() {
                                        if let Err(e) = maybe_cap_reasoning(s, &mut eng, &tok, spec_mode, seq) {
                                            let _ = seq.job.tx.send(StreamEvent::Error(format!("{e:#}")));
                                            seq.had_error = true;
                                            seq.stopped = true;
                                        }
                                    }
                                }
                            }
                        } else {
                            let _ = b;
                        }
                    }
                }
            }

            // 4. Immediately drain any finished slot so the next step can refill it!
            for slot in 0..n_slots {
                let lim = if slot == 0 { eng.max_ctx } else { eng.slot_max_ctx() };
                if active[slot]
                    .as_ref()
                    .is_some_and(|s| s.is_done(has_dflash2, lim))
                {
                    let seq = active[slot].take().unwrap();
                    let over_half = slot == 0 && seq.history.len() > eng.slot_max_ctx();
                    seq.finish(&mut slot_cached[slot], &stats);
                    if over_half {
                        for sc in &mut slot_cached[1..n_slots] {
                            sc.clear();
                        }
                    }
                }
            }
        }
    });
    tx
}

#[allow(clippy::too_many_arguments, clippy::result_large_err)]
fn admit_job_into_slot<'a>(
    slot: usize,
    eng: &mut MgxEngine,
    tok: &'a Arc<Tokenizer>,
    vocab: &Arc<VocabBytes>,
    burst_edit: bool,
    spec_mode: SpecMode,
    slot_cached: &mut Vec<u32>,
    prefix_cache: &mut PrefixCache,
    stats: &Arc<Mutex<LiveStats>>,
    job: GenJob,
) -> std::result::Result<ActiveSeq<'a>, (GenJob, anyhow::Error)> {
    let ctx_lim = if slot == 0 { eng.max_ctx } else { eng.slot_max_ctx() };

    let prep = (|| -> Result<(Vec<u32>, Vec<u32>, Vec<(usize, Arc<EncodedImage>)>)> {
        if !job.images.is_empty() {
            let mut encoded: Vec<(Arc<EncodedImage>, u32)> = Vec::with_capacity(job.images.len());
            for img in &job.images {
                let enc = eng.encode_image_raw(&img.bytes)?;
                let tag = image_prefix_tag(&img.bytes);
                encoded.push((enc, tag));
            }
            let extra: usize = encoded.iter().map(|(e, _)| e.n_tokens + 2).sum();
            let mut exp = Vec::with_capacity(job.prompt_ids.len() + extra);
            let mut keys = Vec::with_capacity(job.prompt_ids.len() + extra);
            let mut spans = Vec::with_capacity(encoded.len());
            let mut img_idx = 0usize;
            for &tid in &job.prompt_ids {
                if tid == TOK_PATCH && img_idx < encoded.len() {
                    let (ref enc, tag) = encoded[img_idx];
                    exp.push(TOK_IMAGE_START);
                    keys.push(TOK_IMAGE_START);
                    let s = exp.len();
                    exp.resize(s + enc.n_tokens, TOK_PATCH);
                    keys.resize(s + enc.n_tokens, tag);
                    spans.push((s, enc.clone()));
                    exp.push(TOK_IMAGE_END);
                    keys.push(TOK_IMAGE_END);
                    img_idx += 1;
                } else {
                    exp.push(tid);
                    keys.push(tid);
                }
            }
            anyhow::ensure!(
                img_idx == encoded.len(),
                "image placeholder mismatch: matched {img_idx} of {} images",
                encoded.len()
            );
            Ok((exp, keys, spans))
        } else {
            Ok((job.prompt_ids.clone(), job.prompt_ids.clone(), Vec::new()))
        }
    })();

    let (expanded_ids, cache_keys, img_spans) = match prep {
        Ok(v) => v,
        Err(e) => return Err((job, e)),
    };

    let prompt_len = expanded_ids.len();
    if prompt_len == 0 {
        return Err((job, anyhow::anyhow!("empty prompt")));
    }
    if prompt_len + 16 > ctx_lim {
        return Err((
            job,
            anyhow::anyhow!("prompt ({prompt_len} tok) exceeds context window ({ctx_lim})"),
        ));
    }

    // 1. Compare live slot rollback (0 ms!) vs Multi-Prefix Host-RAM LRU Cache (~5-10 ms restore!).
    let live_common = clamp_prefix_boundary(
        common_prefix_len(slot_cached, &cache_keys),
        prompt_len,
        &img_spans,
    );
    let rollback = slot_cached.len().saturating_sub(live_common);
    let max_rollback: usize = if cfg!(feature = "metal") { 2048 } else { 512 };
    let live_usable = if live_common > 0 && rollback <= max_rollback {
        live_common
    } else {
        0
    };
    let snap_match = if img_spans.is_empty() {
        prefix_cache.find_best(&cache_keys, &img_spans)
    } else {
        None
    };
    let snap_usable = snap_match.map(|(_, c)| c).unwrap_or(0);

    let t_pre0 = Instant::now();
    let mut prefix_used = 0usize;
    let mut hit_host_cache = false;
    if live_usable > 0 && live_usable >= snap_usable {
        prefix_used = live_usable;
        if slot == 0 {
            eng.pos = prefix_used;
        }
        slot_cached.truncate(prefix_used);
    } else if let Some((snap_idx, snap_common)) = snap_match {
        if eng
            .restore_prefix_snapshot_slot(slot, &prefix_cache.entries[snap_idx], snap_common)
            .is_ok()
        {
            prefix_used = snap_common;
            hit_host_cache = true;
            slot_cached.clear();
            slot_cached.extend_from_slice(&cache_keys[..prefix_used]);
        }
    }
    if prefix_used == 0 {
        if slot == 0 {
            eng.reset();
        }
        slot_cached.clear();
    }

    if let Ok(mut st) = stats.lock() {
        st.state = "prefill";
        st.prompt_tokens = prompt_len;
        st.cached_prompt_tokens = prefix_used;
        st.decoded_tokens = 0;
        st.total_requests += 1;
        if hit_host_cache {
            st.prefix_cache_hits += 1;
        }
        st.prefix_cache_entries = prefix_cache.entries.len();
    }

    let suffix = &expanded_ids[prefix_used..];
    let has_suffix_img = img_spans
        .iter()
        .any(|(s, enc)| *s + enc.n_tokens > prefix_used);
    let first_res = if has_suffix_img {
        eng.prefill_multimodal_slot_with_dflash(slot, prefix_used, suffix, &img_spans)
    } else if eng.has_dflash2() {
        eng.prefill_slot_with_dflash(slot, prefix_used, suffix)
    } else {
        eng.forward(suffix)
    };
    let first = match first_res {
        Ok(f) => f,
        Err(e) => return Err((job, e)),
    };

    // Snapshot new prefix into Host-RAM LRU cache when uncached or extended by >= 256 tokens!
    if img_spans.is_empty()
        && prompt_len >= 64
        && prompt_len <= PREFIX_CACHE_MAX_LEN
        && (prefix_used == 0 || prompt_len - prefix_used >= 256)
    {
        if let Ok(snap) = eng.capture_prefix_snapshot_slot(slot, cache_keys.clone()) {
            prefix_cache.insert(snap);
            if let Ok(mut st) = stats.lock() {
                st.prefix_cache_entries = prefix_cache.entries.len();
            }
        }
    }

    let prefill_ms = t_pre0.elapsed().as_secs_f64() * 1e3;
    let mut history = Vec::with_capacity(prompt_len + job.max_tokens.min(4096));
    history.extend_from_slice(&cache_keys);
    slot_cached.clear();
    slot_cached.extend_from_slice(&cache_keys);

    let mut suffix_drafter = SuffixDrafterV5::new(tok.clone());
    if burst_edit {
        suffix_drafter.on_prefill(history.len());
    }

    let mut rng = XorShift64::new(job.params.seed);
    let initial_recipient = job
        .force_user_recipient
        .then(|| job.forced_recipient.as_deref().unwrap_or("user"));
    let gaad_start_active = initial_recipient == Some("user");
    let gaad = job.response_format.as_ref().and_then(|rf| {
        GaaDRuntime::from_response_format(rf, tok.clone(), vocab.clone(), gaad_start_active)
    });
    let p0 = target_dist_gaad(
        &first[first.len() - 1],
        job.params.temperature,
        job.params.top_k,
        job.params.top_p,
        gaad.as_ref().and_then(|g| g.active.then_some((g, &g.state))),
    );
    let anchor = if spec_mode != SpecMode::Linear && job.params.temperature > 1e-5 {
        exp_race_draw(&p0, job.params.seed, prompt_len).0
    } else {
        sample_from_dist(&p0, rng.next_f32())
    };
    let parser =
        StreamSegmentParser::with_initial_recipient(initial_recipient, job.tool_schemas.clone());
    let mut raw_dec = tok.decode_stream(Vec::new(), DecodeOptions::keep_specials());
    let decoder: Box<dyn FnMut(u32) -> Result<Option<String>> + 'a> =
        Box::new(move |tid| raw_dec.step(&[tid]).map_err(|e| anyhow::anyhow!("{e}")));

    if let Ok(mut st) = stats.lock() {
        st.prefill_tok_per_sec = (suffix.len() as f64) / (prefill_ms / 1e3).max(1e-6);
    }

    let max_tok = job.max_tokens.min(ctx_lim.saturating_sub(prompt_len + 16));
    let adaptive = (spec_mode == SpecMode::TreeZe && job.params.temperature > 1e-5)
        .then(crate::sampling::AdaptiveZe::new);
    let cost_tracker = TreeCostTracker::new(eng.is_nvfp4());
    let chain_thresh = chain_thresh_for_mode(spec_mode);

    let mut seq = ActiveSeq {
        job,
        prompt_len,
        prefix_used,
        prefill_ms,
        t_dec0: Instant::now(),
        max_tok,
        pos: prompt_len,
        anchor,
        rng,
        gaad,
        parser,
        decoder,
        acc_content: String::new(),
        completion_tokens: 0,
        reasoning_tokens: 0,
        reasoning_capped: false,
        n_steps: 0,
        tool_call_count: 0,
        finish_reason: "length",
        stopped: false,
        had_error: false,
        history,
        suffix_drafter,
        gov: SpecGovernor::default(),
        adaptive,
        cost_tracker,
        chain_thresh,
    };

    if max_tok == 0 {
        seq.stopped = true;
    } else if seq.emit_token(anchor) {
        seq.stopped = true;
    } else {
        seq.completion_tokens += 1;
    }
    Ok(seq)
}

/// If `max_reasoning_tokens` was reached while still inside `to=self`, cleanly close reasoning
/// and bridge Target + DFlash-2 KV into `<|eom|><|start|>assistant to=<recipient><|message|>`
/// so the model immediately writes its final answer (with active GaaD JSON schema if configured).
fn maybe_cap_reasoning(
    slot: usize,
    eng: &mut MgxEngine,
    tok: &Arc<Tokenizer>,
    spec_mode: SpecMode,
    seq: &mut ActiveSeq<'_>,
) -> Result<()> {
    let Some(cap) = seq.job.max_reasoning_tokens else {
        return Ok(());
    };
    if seq.stopped
        || seq.reasoning_capped
        || seq.job.tx.is_closed()
        || !seq.parser.is_reasoning()
        || seq.reasoning_tokens < cap
        || seq.completion_tokens >= seq.max_tok
    {
        return Ok(());
    }
    let ctx_lim = if slot == 0 { eng.max_ctx } else { eng.slot_max_ctx() };
    let target_rec = seq.job.forced_recipient.as_deref().unwrap_or("user");
    let hdr_str = format!("assistant to={target_rec}");
    let hdr_ids: Vec<u32> = tok
        .encode(hdr_str.as_str(), &EncodeOptions::no_specials())
        .wait()
        .map_err(|e| anyhow::anyhow!("encode reasoning cap header: {e}"))?
        .first()
        .map(|e| e.ids().to_vec())
        .unwrap_or_default();

    let mut bridge = Vec::with_capacity(hdr_ids.len() + 4);
    bridge.push(seq.anchor);
    bridge.push(TOK_EOM);
    bridge.push(TOK_START);
    bridge.extend_from_slice(&hdr_ids);
    bridge.push(TOK_MESSAGE);

    if seq.pos + bridge.len() + DFLASH_BLOCK_SIZE >= ctx_lim {
        return Ok(());
    }

    let out = if eng.has_dflash2() {
        eng.prefill_slot_with_dflash(slot, seq.pos, &bridge)?
    } else {
        eng.forward(&bridge)?
    };
    seq.history.extend_from_slice(&bridge);
    seq.pos += bridge.len();
    seq.reasoning_capped = true;

    // Feed transition control/header tokens through parser & GaaD (activates GaaD on TOK_MESSAGE!).
    for &tid in &bridge[1..] {
        if seq.emit_token(tid) {
            seq.stopped = true;
            return Ok(());
        }
    }

    let logits = &out[out.len() - 1];
    let p_next = target_dist_gaad(
        logits,
        seq.job.params.temperature,
        seq.job.params.top_k,
        seq.job.params.top_p,
        seq.gaad
            .as_ref()
            .and_then(|g| g.active.then_some((g, &g.state))),
    );
    let next_tok = if spec_mode != SpecMode::Linear && seq.job.params.temperature > 1e-5 {
        exp_race_draw(&p_next, seq.job.params.seed, seq.pos).0
    } else {
        sample_from_dist(&p_next, seq.rng.next_f32())
    };
    if seq.emit_token(next_tok) {
        seq.stopped = true;
    } else {
        seq.completion_tokens += 1;
        seq.anchor = next_tok;
    }
    Ok(())
}

fn draft_slot_tree16(
    slot: usize,
    eng: &mut MgxEngine,
    burst_edit: bool,
    seq: &mut ActiveSeq<'_>,
) -> Result<(DraftTree16, bool)> {
    let gaad_step = seq.gaad.as_ref().map(|rt| GaaDStepCtx {
        rt,
        gate: seq.parser.user_gate(),
    });
    let gaad_has_forced = seq.gaad.as_ref().is_some_and(|g| {
        g.active && g.schema.strict_compact && !g.forced_chain_from(&g.state).is_empty()
    });
    if burst_edit && !gaad_has_forced {
        if let Some(m) = seq.suffix_drafter.draft_high_conf(&seq.history, seq.anchor) {
            return Ok((linear_draft_tree16(seq.anchor, &m), true));
        }
    }
    let mut uniforms = [0.0f32; DFLASH_NUM_SLOTS];
    for u in &mut uniforms {
        *u = seq.rng.next_f32();
    }
    let dr = eng.draft_block_slot(
        slot,
        seq.anchor,
        seq.pos,
        seq.job.params.temperature,
        &uniforms,
    )?;
    let ranking = if let Some(policy) = &mut seq.adaptive {
        let r = policy.pick_ranking(&seq.history);
        policy.record_candidates(seq.history.len(), seq.anchor, &dr, seq.pos, &seq.job.params);
        r
    } else {
        (0.36, 1.0, 0.0)
    };
    let sd_arg = if burst_edit {
        Some(&mut seq.suffix_drafter)
    } else {
        None
    };
    let ht = build_hybrid_tree(
        seq.anchor,
        &dr,
        None,
        &seq.history,
        sd_arg,
        gaad_step.as_ref(),
        seq.pos,
        seq.job.params.temperature,
        seq.job.params.seed,
        ranking,
        &seq.cost_tracker,
        false,
        false,
    );
    match ht {
        HybridTree::Tree16(t) => Ok((t, false)),
        _ => unreachable!("can_use_32=false always produces Tree16"),
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_tree_accept(
    seq: &mut ActiveSeq<'_>,
    block_start: usize,
    acc_path: &[usize],
    acc_toks: &[u32],
    bonus_tok: u32,
    used_suffix: bool,
    rej_seq: &[u32],
    burst_edit: bool,
    step_us: f64,
) {
    seq.pos = block_start + acc_path.len();
    if used_suffix {
        seq.suffix_drafter.on_accept(acc_toks.len(), bonus_tok);
    } else if let Some(policy) = &mut seq.adaptive {
        policy.observe_tree(acc_toks.len() + 1, step_us);
    }
    seq.history.push(seq.anchor);
    seq.history.extend_from_slice(acc_toks);
    if burst_edit && rej_seq.len() >= 3 {
        seq.suffix_drafter.observe_rejected(&seq.history, rej_seq);
    }
    if seq.adaptive.is_none() {
        seq.gov.observe_draft(acc_toks.len() + 1);
    }
    seq.n_steps += 1;

    for &tok_id in acc_toks {
        if seq.completion_tokens >= seq.max_tok || seq.emit_token(tok_id) {
            seq.stopped = true;
            break;
        }
        seq.completion_tokens += 1;
    }
    if !seq.stopped && seq.completion_tokens < seq.max_tok {
        if seq.emit_token(bonus_tok) {
            seq.stopped = true;
        } else {
            seq.completion_tokens += 1;
            seq.anchor = bonus_tok;
        }
    }
}

fn build_tree16_from_draft(
    burst_edit: bool,
    seq: &mut ActiveSeq<'_>,
    dr: &crate::backend::DraftBlockResult,
) -> DraftTree16 {
    let gaad_step = seq.gaad.as_ref().map(|rt| GaaDStepCtx {
        rt,
        gate: seq.parser.user_gate(),
    });
    let ranking = if let Some(policy) = &mut seq.adaptive {
        let r = policy.pick_ranking(&seq.history);
        policy.record_candidates(seq.history.len(), seq.anchor, dr, seq.pos, &seq.job.params);
        r
    } else {
        (0.36, 1.0, 0.0)
    };
    let sd_arg = if burst_edit {
        Some(&mut seq.suffix_drafter)
    } else {
        None
    };
    let ht = build_hybrid_tree(
        seq.anchor,
        dr,
        None,
        &seq.history,
        sd_arg,
        gaad_step.as_ref(),
        seq.pos,
        seq.job.params.temperature,
        seq.job.params.seed,
        ranking,
        &seq.cost_tracker,
        false,
        false,
    );
    match ht {
        HybridTree::Tree16(t) => t,
        _ => unreachable!("can_use_32=false always produces Tree16"),
    }
}

/// True `B in {2, 3, 4}` Continuous-Batching Step:
/// 1. High-confidence suffix slots draft in `0.00 ms` on CPU!
/// 2. Remaining active slots draft together in ONE single-pass Batched DFlash-2 (`M=32/48/64`) CUDA Graph!
/// 3. All `B` trees verify simultaneously in ONE `M=32/48/64` Dual-GPU Target CUDA Graph
///    with overlapped DFlash-2 context commit for ALL `B` slots!
fn step_batch_n(
    eng: &mut MgxEngine,
    burst_edit: bool,
    spec_mode: SpecMode,
    active: &mut [Option<ActiveSeq<'_>>; MAX_BATCH_SLOTS],
    active_ids: &[usize],
) -> Result<()> {
    let round = Instant::now();
    let b = active_ids.len();
    let mut b_pos = [0usize; MAX_BATCH_SLOTS];
    let mut trees: Vec<Option<DraftTree16>> = vec![None; b];
    let mut used_suf = [false; MAX_BATCH_SLOTS];
    let mut need_idx: Vec<usize> = Vec::with_capacity(b);
    let mut draft_req: Vec<(usize, u32, usize, f32, [f32; DFLASH_NUM_SLOTS])> = Vec::with_capacity(b);

    for (bi, &slot) in active_ids.iter().enumerate() {
        let seq = active[slot].as_mut().unwrap();
        b_pos[bi] = seq.pos;
        let gaad_has_forced = seq.gaad.as_ref().is_some_and(|g| {
            g.active && g.schema.strict_compact && !g.forced_chain_from(&g.state).is_empty()
        });
        if burst_edit && !gaad_has_forced {
            if let Some(m) = seq.suffix_drafter.draft_high_conf(&seq.history, seq.anchor) {
                trees[bi] = Some(linear_draft_tree16(seq.anchor, &m));
                used_suf[bi] = true;
                continue;
            }
        }
        let mut uniforms = [0.0f32; DFLASH_NUM_SLOTS];
        for u in &mut uniforms {
            *u = seq.rng.next_f32();
        }
        need_idx.push(bi);
        draft_req.push((slot, seq.anchor, seq.pos, seq.job.params.temperature, uniforms));
    }

    // Single-pass Batched DFlash-2 for 2..4 slots (1 weight read!), or 1-slot fast path!
    if draft_req.len() >= 2 {
        let drs = eng.draft_block_batch(&draft_req)?;
        for (k, dr) in drs.iter().enumerate() {
            let bi = need_idx[k];
            let slot = active_ids[bi];
            let seq = active[slot].as_mut().unwrap();
            trees[bi] = Some(build_tree16_from_draft(burst_edit, seq, dr));
        }
    } else if draft_req.len() == 1 {
        let (slot, anc, pos, temp, ref uniforms) = draft_req[0];
        let dr = eng.draft_block_slot(slot, anc, pos, temp, uniforms)?;
        let bi = need_idx[0];
        let seq = active[slot].as_mut().unwrap();
        trees[bi] = Some(build_tree16_from_draft(burst_edit, seq, &dr));
    }

    let final_trees: Vec<DraftTree16> = trees.into_iter().map(|t| t.unwrap()).collect();
    let mut batch_items: Vec<(usize, usize, &[u32; 16], &[i32; 16], &[u16; 16])> = Vec::with_capacity(b);
    for (bi, &slot) in active_ids.iter().enumerate() {
        let t = &final_trees[bi];
        batch_items.push((slot, b_pos[bi], &t.tokens, &t.depths, &t.masks));
    }
    let v_out = eng.forward_batch_tree16(&batch_items)?;

    let is_mze = spec_mode == SpecMode::TreeMze;
    let mut verified = Vec::with_capacity(b);
    for (bi, &slot) in active_ids.iter().enumerate() {
        let seq = active[slot].as_ref().unwrap();
        let t = &final_trees[bi];
        let g = seq.gaad.as_ref().map(|rt| GaaDStepCtx {
            rt,
            gate: seq.parser.user_gate(),
        });
        let (p, a, bonus) = verify_ze_tree16(
            t,
            &v_out[bi * 16..(bi + 1) * 16],
            b_pos[bi],
            &seq.job.params,
            is_mze,
            g.as_ref(),
        );
        let rej = if burst_edit {
            collect_rejected_branch(&t.tokens, &t.children, &p)
        } else {
            Default::default()
        };
        verified.push((p, a, bonus, rej));
    }

    for (bi, &slot) in active_ids.iter().enumerate() {
        eng.commit_verified_tree_dflash_slot(slot, b_pos[bi], bi * 16, &verified[bi].0, true)?;
    }

    let step_us = round.elapsed().as_micros() as f64;
    for (bi, &slot) in active_ids.iter().enumerate() {
        let seq = active[slot].as_mut().unwrap();
        let (ref p, ref a, bonus, ref rej) = verified[bi];
        apply_tree_accept(seq, b_pos[bi], p, a, bonus, used_suf[bi], rej, burst_edit, step_us);
    }
    Ok(())
}

/// Solo decode step for any non-zero slot when all other slots just drained.
fn step_slot_n_solo(
    slot: usize,
    eng: &mut MgxEngine,
    burst_edit: bool,
    spec_mode: SpecMode,
    seq: &mut ActiveSeq<'_>,
) -> Result<()> {
    let round = Instant::now();
    let b_pos = seq.pos;
    let (tree, used_suf) = draft_slot_tree16(slot, eng, burst_edit, seq)?;
    let v_out = eng.forward_tree16_slot(slot, b_pos, &tree.tokens, &tree.depths, &tree.masks)?;
    let g = seq.gaad.as_ref().map(|rt| GaaDStepCtx {
        rt,
        gate: seq.parser.user_gate(),
    });
    let (p, a, bonus) = verify_ze_tree16(
        &tree,
        &v_out,
        b_pos,
        &seq.job.params,
        spec_mode == SpecMode::TreeMze,
        g.as_ref(),
    );
    let rej = if burst_edit {
        collect_rejected_branch(&tree.tokens, &tree.children, &p)
    } else {
        Default::default()
    };
    eng.commit_verified_tree_dflash_slot(slot, b_pos, 0, &p, true)?;
    let step_us = round.elapsed().as_micros() as f64;
    apply_tree_accept(seq, b_pos, &p, &a, bonus, used_suf, &rej, burst_edit, step_us);
    Ok(())
}

/// Full-speed `B=1` solo decode step on Slot 0 (Wide64 / Wide32 / Chain2 / Tree32 / Tree16 / Tree64).
fn step_slot0_solo(
    eng: &mut MgxEngine,
    burst_edit: bool,
    spec_mode: SpecMode,
    seq: &mut ActiveSeq<'_>,
) -> Result<()> {
    eng.pos = seq.pos;

    if !eng.has_dflash2() {
        let step = eng.forward(&[seq.anchor])?;
        seq.pos = eng.pos;
        seq.history.push(seq.anchor);
        seq.n_steps += 1;
        let pd = target_dist_gaad(
            &step[0],
            seq.job.params.temperature,
            seq.job.params.top_k,
            seq.job.params.top_p,
            seq.gaad.as_ref().and_then(|g| g.active.then_some((g, &g.state))),
        );
        let next_tok = sample_from_dist(&pd, seq.rng.next_f32());
        if seq.emit_token(next_tok) {
            seq.stopped = true;
        } else {
            seq.completion_tokens += 1;
            seq.anchor = next_tok;
        }
        return Ok(());
    }

    let round = Instant::now();
    let gaad_step = seq.gaad.as_ref().map(|rt| GaaDStepCtx {
        rt,
        gate: seq.parser.user_gate(),
    });
    let gaad_has_forced = seq.gaad.as_ref().is_some_and(|g| {
        g.active && g.schema.strict_compact && !g.forced_chain_from(&g.state).is_empty()
    });

    // Wave-8: Confidence-gated ultra-wide M=64 CUDA-graphed linear burst-edit verify (NVFP4)!
    // Proven +13.4 tok/s on exact ZE (324.4 tok/s); opt-in on MZE via MGX_WIDE64=1.
    let wide64_enabled = match std::env::var("MGX_WIDE64").ok().as_deref() {
        Some("1") | Some("true") => true,
        Some("0") | Some("false") => false,
        _ => spec_mode == SpecMode::TreeZe,
    };
    if burst_edit
        && wide64_enabled
        && !gaad_has_forced
        && (seq.job.params.temperature <= 1e-5 || spec_mode != SpecMode::Linear)
        && cfg!(not(feature = "metal"))
        && eng.is_nvfp4()
        && eng.pos + 64 < eng.max_ctx
    {
        if let Some(draft63) = seq.suffix_drafter.draft_wide64(&seq.history, seq.anchor) {
            let block_start = eng.pos;
            let mut blk64 = [0u32; 64];
            blk64[0] = seq.anchor;
            blk64[1..].copy_from_slice(&draft63);
            let v_out = eng.forward_linear64(&blk64)?;
            let (acc_toks, bonus_tok) = verify_linear_ze(
                &draft63,
                &v_out,
                block_start,
                &seq.job.params,
                spec_mode == SpecMode::TreeMze,
                gaad_step.as_ref(),
            );
            eng.commit_verified_dflash(block_start, acc_toks.len() + 1)?;
            seq.pos = eng.pos;
            seq.suffix_drafter.on_accept(acc_toks.len(), bonus_tok);
            seq.history.push(seq.anchor);
            seq.history.extend_from_slice(&acc_toks);
            if acc_toks.len() + 3 <= draft63.len() {
                seq.suffix_drafter
                    .observe_rejected(&seq.history, &draft63[acc_toks.len()..]);
            }
            if seq.adaptive.is_none() {
                seq.gov.observe_draft(acc_toks.len() + 1);
            }
            seq.n_steps += 1;

            for &tok_id in &acc_toks {
                if seq.completion_tokens >= seq.max_tok || seq.emit_token(tok_id) {
                    seq.stopped = true;
                    break;
                }
                seq.completion_tokens += 1;
            }
            if !seq.stopped && seq.completion_tokens < seq.max_tok {
                if seq.emit_token(bonus_tok) {
                    seq.stopped = true;
                } else {
                    seq.completion_tokens += 1;
                    seq.anchor = bonus_tok;
                }
            }
            return Ok(());
        }
    }

    // Wave-5D: Confidence-gated wide M=32 CUDA-graphed linear burst-edit verify!
    if burst_edit
        && !gaad_has_forced
        && (seq.job.params.temperature <= 1e-5 || spec_mode != SpecMode::Linear)
        && eng.pos + 32 < eng.max_ctx
    {
        if let Some(draft31) = seq.suffix_drafter.draft_wide(&seq.history, seq.anchor) {
            let block_start = eng.pos;
            let mut blk32 = [0u32; 32];
            blk32[0] = seq.anchor;
            blk32[1..].copy_from_slice(&draft31);
            let v_out = eng.forward_linear32(&blk32)?;
            let (acc_toks, bonus_tok) = verify_linear_ze(
                &draft31,
                &v_out,
                block_start,
                &seq.job.params,
                spec_mode == SpecMode::TreeMze,
                gaad_step.as_ref(),
            );
            eng.commit_verified_dflash(block_start, acc_toks.len() + 1)?;
            seq.pos = eng.pos;
            seq.suffix_drafter.on_accept(acc_toks.len(), bonus_tok);
            seq.history.push(seq.anchor);
            seq.history.extend_from_slice(&acc_toks);
            if acc_toks.len() + 3 <= draft31.len() {
                seq.suffix_drafter
                    .observe_rejected(&seq.history, &draft31[acc_toks.len()..]);
            }
            if seq.adaptive.is_none() {
                seq.gov.observe_draft(acc_toks.len() + 1);
            }
            seq.n_steps += 1;

            for &tok_id in &acc_toks {
                if seq.completion_tokens >= seq.max_tok || seq.emit_token(tok_id) {
                    seq.stopped = true;
                    break;
                }
                seq.completion_tokens += 1;
            }
            if !seq.stopped && seq.completion_tokens < seq.max_tok {
                if seq.emit_token(bonus_tok) {
                    seq.stopped = true;
                } else {
                    seq.completion_tokens += 1;
                    seq.anchor = bonus_tok;
                }
            }
            return Ok(());
        }
    }

    let mut used_suffix = false;
    let mut draft_ids = [0u32; DFLASH_NUM_SLOTS];
    let mut cand_ids = [[0u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
    let mut q_probs = [[0.0f32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];

    if burst_edit
        && !gaad_has_forced
        && (seq.job.params.temperature <= 1e-5 || spec_mode != SpecMode::Linear)
    {
        if let Some(m) = seq.suffix_drafter.draft_high_conf(&seq.history, seq.anchor) {
            draft_ids = m;
            used_suffix = true;
        }
    }

    if !used_suffix
        && !gaad_has_forced
        && !seq
            .adaptive
            .as_ref()
            .map_or_else(|| seq.gov.should_draft(), |policy| policy.should_draft())
    {
        let block_start = eng.pos;
        let step = eng.forward(&[seq.anchor])?;
        eng.commit_dflash_context(1, block_start)?;
        seq.pos = eng.pos;
        seq.history.push(seq.anchor);
        let pd = target_dist_gaad(
            &step[0],
            seq.job.params.temperature,
            seq.job.params.top_k,
            seq.job.params.top_p,
            seq.gaad.as_ref().and_then(|g| g.active.then_some((g, &g.state))),
        );
        let next_tok = if spec_mode != SpecMode::Linear && seq.job.params.temperature > 1e-5 {
            exp_race_draw(&pd, seq.job.params.seed, block_start).0
        } else {
            sample_from_dist(&pd, seq.rng.next_f32())
        };
        seq.n_steps += 1;
        if let Some(policy) = &mut seq.adaptive {
            policy.observe_single(round.elapsed().as_micros() as f64);
        }
        if seq.emit_token(next_tok) {
            seq.stopped = true;
        } else {
            seq.completion_tokens += 1;
            seq.anchor = next_tok;
        }
        return Ok(());
    }

    let mut dr_opt = None;
    if !used_suffix {
        let mut uniforms = [0.0f32; DFLASH_NUM_SLOTS];
        for u in &mut uniforms {
            *u = seq.rng.next_f32();
        }
        let dr = eng.draft_block(seq.anchor, seq.job.params.temperature, &uniforms)?;
        draft_ids = dr.draft_ids;
        cand_ids = dr.cand_ids;
        q_probs = dr.q_probs;
        dr_opt = Some(dr);
    }

    let block_start = eng.pos;
    if spec_mode != SpecMode::Linear {
        let can_use_32 = cfg!(not(feature = "metal")) && eng.pos + 32 < eng.max_ctx;
        let can_use_64 = cfg!(not(feature = "metal")) && eng.is_nvfp4() && eng.pos + 64 < eng.max_ctx;
        let mut used_chain2 = false;
        let hybrid_tree = if used_suffix {
            HybridTree::Tree16(linear_draft_tree16(seq.anchor, &draft_ids))
        } else {
            let dr = dr_opt.as_ref().unwrap();
            let ranking = if let Some(policy) = &mut seq.adaptive {
                let r = policy.pick_ranking(&seq.history);
                policy.record_candidates(
                    seq.history.len(),
                    seq.anchor,
                    dr,
                    block_start,
                    &seq.job.params,
                );
                r
            } else {
                (0.36, 1.0, 0.0)
            };
            let mut dr2_holder = None;
            if can_use_32
                && seq.cost_tracker.policy != Tree32Policy::Off
                && seq.chain_thresh < 0.999
            {
                if let Some((leaf15_tok, _log_reach15, log_q15, trunk16)) = peek_block1_leaf15(
                    seq.anchor,
                    dr,
                    gaad_step.as_ref(),
                    block_start,
                    seq.job.params.temperature,
                    seq.job.params.seed,
                    ranking,
                ) {
                    let q_prod15 = log_q15.exp();
                    let suf_already_covers = burst_edit
                        && seq
                            .suffix_drafter
                            .query_continuation(&seq.history, &trunk16, 6, 15)
                            .is_some_and(|(_, cont)| cont.len() >= 10);
                    if q_prod15 >= seq.chain_thresh && !suf_already_covers {
                        let mut uniforms2 = [0.0f32; DFLASH_NUM_SLOTS];
                        for u in &mut uniforms2 {
                            *u = seq.rng.next_f32();
                        }
                        let dr2 = eng.draft_block_chained(
                            leaf15_tok,
                            block_start,
                            seq.job.params.temperature,
                            &uniforms2,
                        )?;
                        dr2_holder = Some((leaf15_tok, dr2));
                        used_chain2 = true;
                    }
                }
            }
            let dr2_arg = dr2_holder.as_ref().map(|(tok, d)| (*tok, d));
            let sd_arg = if burst_edit {
                Some(&mut seq.suffix_drafter)
            } else {
                None
            };
            build_hybrid_tree(
                seq.anchor,
                dr,
                dr2_arg,
                &seq.history,
                sd_arg,
                gaad_step.as_ref(),
                block_start,
                seq.job.params.temperature,
                seq.job.params.seed,
                ranking,
                &seq.cost_tracker,
                can_use_32,
                can_use_64,
            )
        };
        let (acc_path, acc_toks, bonus_tok, used_tree32, rej_seq) = match hybrid_tree {
            HybridTree::Tree16(tree) => {
                let v_out = eng.forward_tree16(&tree.tokens, &tree.depths, &tree.masks)?;
                let (p, a, b) = verify_ze_tree16(
                    &tree,
                    &v_out,
                    block_start,
                    &seq.job.params,
                    spec_mode == SpecMode::TreeMze,
                    gaad_step.as_ref(),
                );
                let rej = if burst_edit {
                    collect_rejected_branch(&tree.tokens, &tree.children, &p)
                } else {
                    Default::default()
                };
                let mut p64 = smallvec::SmallVec::<[usize; 64]>::new();
                p64.extend_from_slice(&p);
                let mut a64 = smallvec::SmallVec::<[u32; 64]>::new();
                a64.extend_from_slice(&a);
                (p64, a64, b, false, rej)
            }
            HybridTree::Tree32(tree) => {
                let v_out = eng.forward_tree32(&tree.tokens, &tree.depths, &tree.masks)?;
                let (p, a, b) = verify_ze_tree32(
                    &tree,
                    &v_out,
                    block_start,
                    &seq.job.params,
                    spec_mode == SpecMode::TreeMze,
                    gaad_step.as_ref(),
                );
                let rej = if burst_edit {
                    collect_rejected_branch(&tree.tokens, &tree.children, &p)
                } else {
                    Default::default()
                };
                let mut p64 = smallvec::SmallVec::<[usize; 64]>::new();
                p64.extend_from_slice(&p);
                let mut a64 = smallvec::SmallVec::<[u32; 64]>::new();
                a64.extend_from_slice(&a);
                (p64, a64, b, true, rej)
            }
            HybridTree::Tree64(tree) => {
                let v_out = eng.forward_tree64(&tree.tokens, &tree.depths, &tree.masks)?;
                let (p, a, b) = verify_ze_tree64(
                    &tree,
                    &v_out,
                    block_start,
                    &seq.job.params,
                    spec_mode == SpecMode::TreeMze,
                    gaad_step.as_ref(),
                );
                let rej = if burst_edit {
                    collect_rejected_branch(&tree.tokens, &tree.children, &p)
                } else {
                    Default::default()
                };
                (p, a, b, true, rej)
            }
        };
        eng.commit_verified_tree_dflash(block_start, &acc_path)?;
        let step_us = round.elapsed().as_micros() as f64;
        if !used_suffix && !used_chain2 {
            seq.cost_tracker.observe(used_tree32, step_us);
        }
        apply_tree_accept(
            seq,
            block_start,
            &acc_path,
            &acc_toks,
            bonus_tok,
            used_suffix,
            &rej_seq,
            burst_edit,
            step_us,
        );
        return Ok(());
    }

    let mut blk = Vec::with_capacity(DFLASH_BLOCK_SIZE);
    blk.push(seq.anchor);
    blk.extend_from_slice(&draft_ids);
    let v_out = eng.forward(&blk)?;

    let mut n_acc = 0usize;
    let mut bonus_tok = 0u32;
    let mut rejected = false;
    for j in 0..DFLASH_NUM_SLOTS {
        let p_dist = target_dist(
            &v_out[j],
            seq.job.params.temperature,
            seq.job.params.top_k,
            seq.job.params.top_p,
        );
        let dt = draft_ids[j];
        if seq.job.params.temperature <= 1e-5 || used_suffix {
            if p_dist[0].0 == dt {
                n_acc += 1;
            } else {
                bonus_tok = p_dist[0].0;
                rejected = true;
                break;
            }
        } else {
            let p_val = p_dist.iter().find(|&&(id, _)| id == dt).map(|x| x.1).unwrap_or(0.0);
            let mut q_val = 0.0f32;
            for c in 0..DFLASH_TOP_K {
                if cand_ids[j][c] == dt {
                    q_val = q_probs[j][c];
                    break;
                }
            }
            let accept_p = if q_val > 0.0 { (p_val / q_val).min(1.0) } else { 0.0 };
            if seq.rng.next_f32() < accept_p {
                n_acc += 1;
            } else {
                bonus_tok = sample_residual(&p_dist, &cand_ids[j], &q_probs[j], seq.rng.next_f32());
                rejected = true;
                break;
            }
        }
    }
    if !rejected {
        let p_last = target_dist(
            &v_out[DFLASH_NUM_SLOTS],
            seq.job.params.temperature,
            seq.job.params.top_k,
            seq.job.params.top_p,
        );
        bonus_tok = sample_from_dist(&p_last, seq.rng.next_f32());
    }

    eng.commit_verified_dflash(block_start, n_acc + 1)?;
    seq.pos = eng.pos;
    seq.history.push(seq.anchor);
    seq.history.extend_from_slice(&draft_ids[..n_acc]);
    seq.gov.observe_draft(n_acc + 1);
    seq.n_steps += 1;

    for &tok_id in &draft_ids[..n_acc] {
        if seq.completion_tokens >= seq.max_tok || seq.emit_token(tok_id) {
            seq.stopped = true;
            break;
        }
        seq.completion_tokens += 1;
    }
    if !seq.stopped && seq.completion_tokens < seq.max_tok {
        if seq.emit_token(bonus_tok) {
            seq.stopped = true;
        } else {
            seq.completion_tokens += 1;
            seq.anchor = bonus_tok;
        }
    }
    Ok(())
}
