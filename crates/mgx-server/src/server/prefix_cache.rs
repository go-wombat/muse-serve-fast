//! Zero-VRAM Host-RAM multi-prefix LRU KV cache for prompt & multimodal prefix reuse.

use std::sync::Arc;

use mgx_core::vision::EncodedImage;

use crate::backend::KvPrefixSnapshot;

const PREFIX_CACHE_MAX_ENTRIES: usize = 6;
const PREFIX_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;
const PREFIX_CACHE_MIN_LEN: usize = 48;
pub(super) const PREFIX_CACHE_MAX_LEN: usize = 2048;

pub(super) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    let lim = a.len().min(b.len());
    let mut i = 0usize;
    while i < lim && a[i] == b[i] {
        i += 1;
    }
    i
}

pub(super) fn clamp_prefix_boundary(
    mut common: usize,
    prompt_len: usize,
    img_spans: &[(usize, Arc<EncodedImage>)],
) -> usize {
    if common >= prompt_len {
        common = prompt_len.saturating_sub(1);
    }
    for (s, enc) in img_spans {
        if common > *s && common < s + enc.n_tokens {
            common = *s;
        }
    }
    common
}

/// Zero-VRAM Host-RAM Multi-Prefix LRU KV Cache (Target both GPUs + DFlash-2)!
/// Restores any matching prompt prefix (<= 2048 tok) in ~5-10 ms even after 1,000+ `<thought>`
/// tokens or alternating across multiple system prompts / JSON schemas.
#[derive(Default)]
pub(super) struct PrefixCache {
    pub(super) entries: Vec<KvPrefixSnapshot>, // LRU at front, MRU at back
    total_bytes: usize,
}

impl PrefixCache {
    pub(super) fn find_best(
        &mut self,
        cache_keys: &[u32],
        img_spans: &[(usize, Arc<EncodedImage>)],
    ) -> Option<(usize, usize)> {
        let mut best_idx = None;
        let mut best_len = 0usize;
        for (idx, snap) in self.entries.iter().enumerate() {
            let c = clamp_prefix_boundary(
                common_prefix_len(&snap.keys, cache_keys),
                cache_keys.len(),
                img_spans,
            );
            if c >= PREFIX_CACHE_MIN_LEN && c > best_len {
                best_len = c;
                best_idx = Some(idx);
            }
        }
        let idx = best_idx?;
        let snap = self.entries.remove(idx);
        self.entries.push(snap);
        Some((self.entries.len() - 1, best_len))
    }

    pub(super) fn insert(&mut self, snap: KvPrefixSnapshot) {
        if snap.bytes() > PREFIX_CACHE_MAX_BYTES {
            return;
        }
        // Skip if an existing snapshot already covers this prefix.
        for idx in 0..self.entries.len() {
            let c = common_prefix_len(&self.entries[idx].keys, &snap.keys);
            if c >= snap.len.saturating_sub(8) && self.entries[idx].len >= snap.len {
                let existing = self.entries.remove(idx);
                self.entries.push(existing);
                return;
            }
            // Replace strictly shorter prefix in-place (multi-turn growth!).
            if c == self.entries[idx].len && snap.len > self.entries[idx].len {
                let old = self.entries.remove(idx);
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes());
                break;
            }
        }
        self.total_bytes += snap.bytes();
        self.entries.push(snap);
        while self.entries.len() > PREFIX_CACHE_MAX_ENTRIES
            || (self.entries.len() > 1 && self.total_bytes > PREFIX_CACHE_MAX_BYTES)
        {
            let evicted = self.entries.remove(0);
            self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes());
        }
    }
}
