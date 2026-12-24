// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Session-based management metadata and hybrid semantic/fixed segment slicing.
//!
//! Control-plane state is tracked per active session to keep metadata O(sessions),
//! while storage-tier placement, release, prefetch, and recompute decisions act on
//! coarse page-aligned segments:
//!   1. Semantic boundaries first: shared system prompt, fork/group ancestor prefix,
//!      and context compaction watermark.
//!   2. Fixed page-aligned chunks (e.g. 16K or 32K tokens) for long history spans
//!      so 128K-512K contexts never trigger monolithic DRAM/SSD transfers.

use crate::models::SessionIdentity;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Classification of a sliced prefix segment used by Past/Present/Future scoring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentKind {
    /// Global or cross-session shared system prompt prefix.
    SharedSystem,
    /// Shared ancestor across branches, parent/child tasks, or RL prompt group rollouts.
    SharedAncestor,
    /// Historical context superseded by a compaction watermark (eligible for release).
    CompactedHistory,
    /// Fixed-size page-aligned chunk inside a long session history.
    HistoryChunk,
    /// Final exclusive tail of a single session/branch.
    ExclusiveTail,
}

/// Optional semantic cut points (in tokens) known for a session prefix.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SemanticBoundaries {
    /// End of global/shared system prompt prefix (tokens).
    pub system_prompt_end_tokens: Option<u64>,
    /// Fork point or shared ancestor prefix length (e.g. parent session or RL group prompt).
    pub fork_point_tokens: Option<u64>,
    /// Context compaction watermark: tokens before this offset were summarized/compacted.
    pub compaction_watermark_tokens: Option<u64>,
}

/// A single page-aligned KV segment ready for tiering, prefetch, release, or recompute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// Content-addressed deterministic segment ID shared across sessions with identical prefix range.
    pub segment_id: String,
    pub kind: SegmentKind,
    pub start_token: u64,
    pub end_token: u64,
    pub start_page: usize,
    pub end_page: usize,
    /// Ordered 256-bit hex SGLang Storage Hashes covering `[start_page, end_page)`.
    pub page_hashes: Vec<String>,
    /// Estimated KV bytes across all layers (`(end_token - start_token) * bytes_per_token`).
    pub bytes: u64,
    /// Number of active sessions/branches currently referencing this exact segment content.
    pub shared_refs: u32,
}

impl Segment {
    pub fn token_len(&self) -> u64 {
        self.end_token.saturating_sub(self.start_token)
    }

    pub fn token_range(&self) -> [u64; 2] {
        [self.start_token, self.end_token]
    }
}

/// Slice an ordered page-aligned list of 256-bit Storage Hashes into hybrid segments.
///
/// Guarantees:
/// - Output segments partition `[0, page_hashes.len())` contiguously with zero gaps or overlaps.
/// - Every semantic boundary (system prompt, fork point, compaction watermark) rounded down to
///   `page_size` is preserved as an exact segment edge.
/// - Every span longer than `chunk_tokens` is split into page-aligned chunks of at most
///   `chunk_tokens` tokens.
pub fn slice_hybrid_segments(
    page_hashes: &[String],
    page_size: u64,
    boundaries: &SemanticBoundaries,
    chunk_tokens: usize,
    bytes_per_token: u64,
) -> Vec<Segment> {
    let total_pages = page_hashes.len();
    if total_pages == 0 || page_size == 0 {
        return Vec::new();
    }
    let page_sz = page_size as usize;
    let chunk_pages = (chunk_tokens / page_sz).max(1);

    let to_page = |tok: u64| -> usize { ((tok / page_size) as usize).min(total_pages) };
    let sys_page = boundaries
        .system_prompt_end_tokens
        .map(to_page)
        .unwrap_or(0);
    let fork_page = boundaries.fork_point_tokens.map(to_page).unwrap_or(0);
    let compact_page = boundaries
        .compaction_watermark_tokens
        .map(to_page)
        .unwrap_or(0);

    let mut semantic_cuts = BTreeSet::new();
    semantic_cuts.insert(0usize);
    semantic_cuts.insert(total_pages);
    for p in [sys_page, fork_page, compact_page] {
        if p > 0 && p < total_pages {
            semantic_cuts.insert(p);
        }
    }

    let cut_vec: Vec<usize> = semantic_cuts.into_iter().collect();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for pair in cut_vec.windows(2) {
        let mut cursor = pair[0];
        let limit = pair[1];
        while cursor < limit {
            let next = (cursor + chunk_pages).min(limit);
            ranges.push((cursor, next));
            cursor = next;
        }
    }

    let num_segments = ranges.len();
    ranges
        .into_iter()
        .enumerate()
        .map(|(idx, (start_page, end_page))| {
            let start_token = start_page as u64 * page_size;
            let end_token = end_page as u64 * page_size;
            let slice = page_hashes[start_page..end_page].to_vec();
            let last_hash_tag = slice
                .last()
                .map(|h| &h[..h.len().min(12)])
                .unwrap_or("empty");
            let segment_id = format!("seg-{start_token}-{end_token}-{last_hash_tag}");
            let kind = if compact_page > 0 && end_page <= compact_page {
                SegmentKind::CompactedHistory
            } else if sys_page > 0 && end_page <= sys_page {
                SegmentKind::SharedSystem
            } else if fork_page > 0 && end_page <= fork_page {
                SegmentKind::SharedAncestor
            } else if idx + 1 == num_segments {
                SegmentKind::ExclusiveTail
            } else {
                SegmentKind::HistoryChunk
            };
            let bytes = end_token
                .saturating_sub(start_token)
                .saturating_mul(bytes_per_token);
            Segment {
                segment_id,
                kind,
                start_token,
                end_token,
                start_page,
                end_page,
                page_hashes: slice,
                bytes,
                shared_refs: 1,
            }
        })
        .collect()
}

/// Content-addressed key for cross-session segment reference counting.
/// Because SGLang Storage Hashes are chained SHA-256 digests from page 0,
/// `(start_page, end_page, last_page_hash)` uniquely identifies the exact prefix content.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SegmentKey {
    start_page: usize,
    end_page: usize,
    last_hash: String,
}

impl SegmentKey {
    fn from_segment(seg: &Segment) -> Self {
        Self {
            start_page: seg.start_page,
            end_page: seg.end_page,
            last_hash: seg.page_hashes.last().cloned().unwrap_or_default(),
        }
    }
}

/// Tracks active sessions' sliced segments in O(active_sessions * segments_per_session)
/// with exact page-level refcounting so growing tails and shared prefixes across different
/// segment boundaries can NEVER be emitted as unreferenced/evictable while any session holds them.
#[derive(Default)]
pub struct SharedPrefixTracker {
    /// Segment content key -> active owning sessions.
    owners: BTreeMap<SegmentKey, BTreeSet<SessionIdentity>>,
    /// Session -> currently registered segment keys & page hashes for fast update/release.
    session_segments: BTreeMap<SessionIdentity, Vec<Segment>>,
    /// First-page hash -> active sessions sharing the leading page (fast system-prompt detection).
    leading_page_owners: BTreeMap<String, BTreeSet<SessionIdentity>>,
    /// Exact per-page reference count across all active sessions.
    page_refs: HashMap<String, u32>,
}

impl SharedPrefixTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Detect the longest common prefix (in pages) shared between `page_hashes` and any other
    /// active session that shares page 0, bounded by `max_system_pages`.
    pub fn detect_shared_prefix_pages(
        &self,
        session: &SessionIdentity,
        page_hashes: &[String],
        max_system_pages: usize,
    ) -> Option<usize> {
        let first = page_hashes.first()?;
        let peers = self.leading_page_owners.get(first)?;
        let mut best_shared = 0usize;
        for peer in peers {
            if peer == session {
                continue;
            }
            let Some(peer_segs) = self.session_segments.get(peer) else {
                continue;
            };
            let mut matched = 0usize;
            'seg_loop: for seg in peer_segs {
                for (offset, hash) in seg.page_hashes.iter().enumerate() {
                    let idx = seg.start_page + offset;
                    if idx >= page_hashes.len() || page_hashes[idx] != *hash {
                        break 'seg_loop;
                    }
                    matched = idx + 1;
                }
            }
            best_shared = best_shared.max(matched);
            if best_shared >= max_system_pages && max_system_pages > 0 {
                break;
            }
        }
        (best_shared > 0).then_some(best_shared)
    }

    /// Register or replace a session's segments, updating `shared_refs` and upgrading
    /// segments referenced by >= 2 active sessions to `SharedSystem` / `SharedAncestor`.
    /// Returns the updated segment list and any superseded exclusive segments filtered strictly
    /// to pages whose cluster-wide `page_refs` dropped to 0 (never includes live growing tails!).
    pub fn update_session(
        &mut self,
        session: &SessionIdentity,
        mut segments: Vec<Segment>,
    ) -> (Vec<Segment>, Vec<Segment>) {
        let old = self.session_segments.remove(session).unwrap_or_default();
        let new_keys: BTreeSet<SegmentKey> =
            segments.iter().map(SegmentKey::from_segment).collect();

        // Increment page_refs for the NEW turn FIRST before decrementing old pages so any page
        // retained across growing turns (`[16K..30K]` -> `[16K..32K]`) stays >= 1!
        for seg in &segments {
            for hash in &seg.page_hashes {
                let cnt = self.page_refs.entry(hash.clone()).or_insert(0);
                *cnt = cnt.saturating_add(1);
            }
        }

        // Remove old references that are no longer present in the updated session.
        let mut released_exclusive = Vec::new();
        if let Some(first_old) = old.first().and_then(|s| s.page_hashes.first()) {
            if let Some(set) = self.leading_page_owners.get_mut(first_old) {
                set.remove(session);
                if set.is_empty() {
                    self.leading_page_owners.remove(first_old);
                }
            }
        }
        for mut seg in old {
            let key = SegmentKey::from_segment(&seg);
            let mut became_unreferenced = false;
            if let Some(set) = self.owners.get_mut(&key) {
                set.remove(session);
                if set.is_empty() {
                    self.owners.remove(&key);
                    became_unreferenced = true;
                }
            }
            let mut dead_pages = Vec::new();
            for hash in seg.page_hashes {
                let dropped_to_zero = match self.page_refs.get_mut(&hash) {
                    Some(cnt) if *cnt > 1 => {
                        *cnt -= 1;
                        false
                    }
                    Some(_) => {
                        self.page_refs.remove(&hash);
                        true
                    }
                    None => true,
                };
                if dropped_to_zero {
                    dead_pages.push(hash);
                }
            }
            if became_unreferenced && !new_keys.contains(&key) && !dead_pages.is_empty() {
                seg.page_hashes = dead_pages;
                seg.shared_refs = 0;
                released_exclusive.push(seg);
            }
        }

        // Insert new segment ownership and refresh shared_refs.
        if let Some(first_new) = segments.first().and_then(|s| s.page_hashes.first()) {
            self.leading_page_owners
                .entry(first_new.clone())
                .or_default()
                .insert(session.clone());
        }
        for seg in &mut segments {
            let key = SegmentKey::from_segment(seg);
            let set = self.owners.entry(key).or_default();
            set.insert(session.clone());
            seg.shared_refs = set.len().min(u32::MAX as usize) as u32;
            if seg.shared_refs >= 2 && seg.kind != SegmentKind::CompactedHistory {
                seg.kind = if seg.start_page == 0 {
                    SegmentKind::SharedSystem
                } else {
                    SegmentKind::SharedAncestor
                };
            }
        }

        self.session_segments
            .insert(session.clone(), segments.clone());
        (segments, released_exclusive)
    }

    /// Remove a finished/cancelled session and return segments filtered strictly to pages whose
    /// cluster-wide `page_refs` dropped to 0 (safe to evict without touching any live session,
    /// even when sessions share pages across differing segment boundaries).
    pub fn remove_session(&mut self, session: &SessionIdentity) -> Vec<Segment> {
        let Some(old) = self.session_segments.remove(session) else {
            return Vec::new();
        };
        if let Some(first_old) = old.first().and_then(|s| s.page_hashes.first()) {
            if let Some(set) = self.leading_page_owners.get_mut(first_old) {
                set.remove(session);
                if set.is_empty() {
                    self.leading_page_owners.remove(first_old);
                }
            }
        }
        let mut unreferenced = Vec::new();
        for mut seg in old {
            let key = SegmentKey::from_segment(&seg);
            if let Some(set) = self.owners.get_mut(&key) {
                set.remove(session);
                if set.is_empty() {
                    self.owners.remove(&key);
                }
            }
            let mut dead_pages = Vec::new();
            for hash in seg.page_hashes {
                let dropped_to_zero = match self.page_refs.get_mut(&hash) {
                    Some(cnt) if *cnt > 1 => {
                        *cnt -= 1;
                        false
                    }
                    Some(_) => {
                        self.page_refs.remove(&hash);
                        true
                    }
                    None => true,
                };
                if dropped_to_zero {
                    dead_pages.push(hash);
                }
            }
            if !dead_pages.is_empty() {
                seg.page_hashes = dead_pages;
                seg.shared_refs = 0;
                unreferenced.push(seg);
            }
        }
        unreferenced
    }

    /// Return current exact cluster-wide active session refcount for a single storage page hash.
    pub fn page_ref_count(&self, page_hash: &str) -> u32 {
        self.page_refs.get(page_hash).copied().unwrap_or(0)
    }

    /// Return current segments for a session with live `shared_refs`.
    pub fn segments_for(&self, session: &SessionIdentity) -> Vec<Segment> {
        let Some(segs) = self.session_segments.get(session) else {
            return Vec::new();
        };
        segs.iter()
            .map(|seg| {
                let mut cloned = seg.clone();
                let key = SegmentKey::from_segment(seg);
                cloned.shared_refs = self
                    .owners
                    .get(&key)
                    .map_or(0, |s| s.len().min(u32::MAX as usize) as u32);
                cloned
            })
            .collect()
    }

    /// Clear all tracked prefix references (e.g. RL `weight_update` invalidation).
    pub fn clear(&mut self) {
        self.owners.clear();
        self.session_segments.clear();
        self.leading_page_owners.clear();
        self.page_refs.clear();
    }

    pub fn active_session_count(&self) -> usize {
        self.session_segments.len()
    }

    pub fn unique_segment_count(&self) -> usize {
        self.owners.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_hashes(prefix: &str, count: usize) -> Vec<String> {
        (0..count)
            .map(|i| format!("{prefix:0>16}{i:048x}"))
            .collect()
    }

    fn sid(name: &str) -> SessionIdentity {
        SessionIdentity {
            caller_id: "router".into(),
            session_id: name.into(),
            incarnation: "inc-1".into(),
        }
    }

    #[test]
    fn hybrid_slicer_preserves_semantic_boundaries_and_fixed_chunks_for_512k() {
        // 512K tokens with page_size=64 => 8192 pages.
        let page_size = 64u64;
        let total_pages = 8192usize;
        let hashes = fake_hashes("a", total_pages);
        let boundaries = SemanticBoundaries {
            system_prompt_end_tokens: Some(4_096), // 64 pages
            fork_point_tokens: Some(24_576),       // 384 pages (span 20,480 > 16,384 => split!)
            compaction_watermark_tokens: None,
        };
        let segs = slice_hybrid_segments(&hashes, page_size, &boundaries, 16_384, 262_144);
        assert!(!segs.is_empty());
        // First segment is exact system prompt [0, 4096).
        assert_eq!(segs[0].kind, SegmentKind::SharedSystem);
        assert_eq!(segs[0].token_range(), [0, 4_096]);
        // Fork span [4096, 24576) = 20,480 tokens > 16,384 => splits into [4096, 20480) and [20480, 24576).
        assert_eq!(segs[1].kind, SegmentKind::SharedAncestor);
        assert_eq!(segs[1].token_range(), [4_096, 20_480]);
        assert_eq!(segs[2].kind, SegmentKind::SharedAncestor);
        assert_eq!(segs[2].token_range(), [20_480, 24_576]);
        // Contiguous full coverage up to 524,288 tokens and every segment <= 16,384 tokens.
        let mut expected_start = 0u64;
        for seg in &segs {
            assert_eq!(seg.start_token, expected_start);
            assert!(seg.token_len() <= 16_384);
            assert_eq!(seg.page_hashes.len() as u64, seg.token_len() / page_size);
            expected_start = seg.end_token;
        }
        assert_eq!(expected_start, 524_288);
        assert_eq!(segs.last().unwrap().kind, SegmentKind::ExclusiveTail);
    }

    #[test]
    fn shared_prefix_tracker_counts_refs_and_protects_shared_segments_on_remove() {
        let mut tracker = SharedPrefixTracker::new();
        let mut shared = fake_hashes("sys", 128);
        let tail_a = fake_hashes("taila", 128);
        let tail_b = fake_hashes("tailb", 128);

        let mut hashes_a = shared.clone();
        hashes_a.extend(tail_a);
        shared.extend(tail_b);
        let hashes_b = shared;

        let s1 = sid("s1");
        let s2 = sid("s2");
        let b = SemanticBoundaries {
            system_prompt_end_tokens: Some(128 * 64),
            ..Default::default()
        };
        let segs_a = slice_hybrid_segments(&hashes_a, 64, &b, 16_384, 262_144);
        let (segs_a, _) = tracker.update_session(&s1, segs_a);
        assert_eq!(segs_a[0].shared_refs, 1);

        // Second session detects exact 128-page common prefix automatically.
        let detected = tracker.detect_shared_prefix_pages(&s2, &hashes_b, 256);
        assert_eq!(detected, Some(128));

        let segs_b = slice_hybrid_segments(&hashes_b, 64, &b, 16_384, 262_144);
        let (segs_b, _) = tracker.update_session(&s2, segs_b);
        assert_eq!(segs_b[0].shared_refs, 2);
        assert_eq!(segs_b[0].kind, SegmentKind::SharedSystem);
        assert_eq!(segs_b[1].shared_refs, 1);

        // Removing s1 releases ONLY s1's exclusive tail, never the shared system segment.
        let unreferenced = tracker.remove_session(&s1);
        assert_eq!(unreferenced.len(), 1);
        assert_eq!(unreferenced[0].start_page, 128);
        assert_eq!(tracker.segments_for(&s2)[0].shared_refs, 1);

        // Removing s2 releases both remaining segments.
        let unreferenced2 = tracker.remove_session(&s2);
        assert_eq!(unreferenced2.len(), 2);
        assert_eq!(tracker.unique_segment_count(), 0);
    }

    #[test]
    fn compaction_watermark_marks_superseded_history_segments() {
        let hashes = fake_hashes("c", 512);
        let boundaries = SemanticBoundaries {
            system_prompt_end_tokens: Some(4_096),
            fork_point_tokens: None,
            compaction_watermark_tokens: Some(16_384),
        };
        let segs = slice_hybrid_segments(&hashes, 64, &boundaries, 16_384, 262_144);
        assert_eq!(segs[0].kind, SegmentKind::CompactedHistory);
        assert_eq!(segs[1].kind, SegmentKind::CompactedHistory);
        assert_eq!(segs[1].end_token, 16_384);
        assert_eq!(segs[2].kind, SegmentKind::ExclusiveTail);
    }

    #[test]
    fn growing_turn_and_mismatched_shared_prefix_never_release_live_pages() {
        let mut tracker = SharedPrefixTracker::new();
        let sys = fake_hashes("sys", 32);
        let mut a_t1 = sys.clone();
        a_t1.extend(fake_hashes("a1", 100)); // 132 pages -> [0..132]

        let mut a_t2 = a_t1.clone();
        a_t2.extend(fake_hashes("a2", 60)); // 192 pages -> [0..192] (tail grew!)

        let s1 = sid("s-grow");
        let segs_t1 = slice_hybrid_segments(&a_t1, 64, &SemanticBoundaries::default(), 16_384, 1);
        let (_, sup1) = tracker.update_session(&s1, segs_t1);
        assert!(sup1.is_empty());

        // Turn 2 grows monotonically: old ExclusiveTail [0..132] became [0..192].
        // ZERO live pages may be returned as superseded!
        let segs_t2 = slice_hybrid_segments(&a_t2, 64, &SemanticBoundaries::default(), 16_384, 1);
        let (_, sup2) = tracker.update_session(&s1, segs_t2);
        assert!(
            sup2.is_empty(),
            "monotonically growing turn must never release live prefix pages: {sup2:?}"
        );

        // Session s2 shares the same 32-page system prompt with a DIFFERENT segment boundary!
        let mut b_t1 = sys.clone();
        b_t1.extend(fake_hashes("b1", 50));
        let s2 = sid("s-peer");
        let segs_b = slice_hybrid_segments(
            &b_t1,
            64,
            &SemanticBoundaries {
                system_prompt_end_tokens: Some(32 * 64),
                ..Default::default()
            },
            16_384,
            1,
        );
        tracker.update_session(&s2, segs_b);

        // Finishing s1 MUST NOT emit any of the 32 shared system pages still held by s2!
        let unref_s1 = tracker.remove_session(&s1);
        let emitted_pages: BTreeSet<&String> = unref_s1
            .iter()
            .flat_map(|seg| seg.page_hashes.iter())
            .collect();
        for sys_page in &sys {
            assert!(
                !emitted_pages.contains(sys_page),
                "shared system page still held by s2 must never be evicted"
            );
            assert_eq!(tracker.page_ref_count(sys_page), 1);
        }
        assert_eq!(emitted_pages.len(), 160); // ONLY s1's 160 exclusive pages!
    }
}
