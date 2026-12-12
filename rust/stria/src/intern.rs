// SPDX-License-Identifier: BSD-2-Clause

//! Zero-key-duplication arena hash-consing tables:
//! - [`InternTable`]: `64B` single-cache-line `IndexedGroup` table (`5.33 B/slot`)
//!   with tombstone-free deletion and self-healing [`crate::OverflowFilter`].
//! - [`IdTable`]: packed `u64` (`36-bit` hash tag + `28-bit` ID) table with
//!   zero-callback O(N) `grow()` for variable-length DAG / NbE nodes.

use alloc::vec;
use alloc::vec::Vec;
use fearless_simd::Level;

use crate::default_simd_level;
use crate::group::{GROUP_SLOTS, IndexedGroup};

const LOAD_NUM: usize = 7;
const LOAD_DEN: usize = 8;
const ID_MASK: u64 = 0x0FFF_FFFF;

#[inline(always)]
const fn next_pow2_min2(n: usize) -> usize {
    if n <= 2 { 2 } else { n.next_power_of_two() }
}

#[inline(always)]
const fn max_len_for_groups(num_groups: usize) -> usize {
    let total = num_groups * GROUP_SLOTS;
    let scaled = (total * LOAD_NUM) / LOAD_DEN;
    if scaled >= total { total - 1 } else { scaled }
}

#[inline]
const fn groups_needed_for(elements: usize) -> usize {
    if elements == 0 {
        return 2;
    }
    let min_slots = (elements * LOAD_DEN).div_ceil(LOAD_NUM);
    let mut g = next_pow2_min2(min_slots.div_ceil(GROUP_SLOTS));
    while max_len_for_groups(g) < elements {
        g *= 2;
    }
    g
}

/// Independent double-hashed triangular probe sequence over `2^p` groups.
struct ProbeSeq {
    idx: usize,
    step: usize,
    delta: usize,
    mask: usize,
    depth: usize,
}

impl ProbeSeq {
    #[inline(always)]
    const fn new(hash: u64, shift: u32, mask: usize) -> Self {
        let step = ((hash >> 12) as usize) | 1;
        Self {
            idx: (hash >> shift) as usize,
            step,
            delta: step,
            mask,
            depth: 0,
        }
    }

    #[inline(always)]
    fn advance(&mut self) {
        self.idx = self.idx.wrapping_add(self.delta) & self.mask;
        self.delta = self.delta.wrapping_add(self.step);
        self.depth += 1;
    }
}

/// First-class `64B` cache-line index table storing only `(h2, u32)` pairs.
///
/// Eliminates key duplication when canonical nodes (`Value`, `Expr`, `Level`,
/// or dense `(K, V)` entries) already live in a `u32`-indexed arena or `Vec`.
#[derive(Clone, Debug)]
pub struct InternTable {
    groups: Vec<IndexedGroup>,
    len: usize,
    max_len: usize,
    shift: u32,
    level: Level,
}

impl Default for InternTable {
    fn default() -> Self {
        Self::new()
    }
}

impl InternTable {
    /// Creates an empty [`InternTable`] detecting the host [`Level`].
    #[inline]
    pub fn new() -> Self {
        Self::with_capacity_and_level(0, default_simd_level())
    }

    /// Creates an [`InternTable`] pre-sized for `capacity` entries.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_and_level(capacity, default_simd_level())
    }

    /// Creates an [`InternTable`] with an explicit [`Level`] (suitable for `no_std`).
    #[inline]
    pub fn with_capacity_and_level(capacity: usize, level: Level) -> Self {
        if capacity == 0 {
            return Self {
                groups: Vec::new(),
                len: 0,
                max_len: 0,
                shift: 63,
                level,
            };
        }
        let num_groups = groups_needed_for(capacity);
        let shift = 64 - num_groups.trailing_zeros();
        Self {
            groups: vec![IndexedGroup::default(); num_groups],
            len: 0,
            max_len: max_len_for_groups(num_groups),
            shift,
            level,
        }
    }

    /// Active SIMD dispatch level.
    #[inline(always)]
    pub const fn simd_level(&self) -> Level {
        self.level
    }

    /// Number of indexed IDs currently stored.
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when empty.
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total heap bytes allocated by the backing `IndexedGroup` buffer.
    #[inline(always)]
    pub fn allocated_bytes(&self) -> usize {
        self.groups.capacity() * core::mem::size_of::<IndexedGroup>()
    }

    /// Resets all group headers in place without freeing the group array,
    /// enabling zero-allocation reuse across verification sessions.
    #[inline]
    pub fn clear(&mut self) {
        if self.len > 0 {
            for g in &mut self.groups {
                g.header.clear();
            }
            self.len = 0;
        }
    }

    /// Looks up an existing `u32` ID matching `hash` and `eq_id`.
    #[inline]
    pub fn find_id(&self, hash: u64, mut eq_id: impl FnMut(u32) -> bool) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let mask = self.groups.len() - 1;
        let mut seq = ProbeSeq::new(hash, self.shift, mask);
        for step in 0..=mask {
            let g = &self.groups[seq.idx];
            let mut m = g.header.match_tag_swar(hash);
            while m != 0 {
                let slot = m.trailing_zeros() as usize;
                let candidate = g.ids[slot];
                if eq_id(candidate) {
                    return Some(candidate);
                }
                m &= m - 1;
            }
            if !g.header.overflow.may_have_overflow(hash) || step == mask {
                return None;
            }
            seq.advance();
        }
        None
    }

    #[inline]
    pub(crate) fn probe_slot(
        &mut self,
        hash: u64,
        mut eq_id: impl FnMut(u32) -> bool,
        rehash_of: impl Fn(u32) -> u64,
    ) -> Result<u32, (usize, usize, usize)> {
        if self.len >= self.max_len {
            self.grow(rehash_of);
        }
        let mask = self.groups.len() - 1;
        let mut seq = ProbeSeq::new(hash, self.shift, mask);
        let mut first_empty: Option<(usize, usize, usize)> = None;

        for step in 0..=mask {
            let g = &self.groups[seq.idx];
            let mut m = g.header.match_tag_swar(hash);
            while m != 0 {
                let slot = m.trailing_zeros() as usize;
                let candidate = g.ids[slot];
                if eq_id(candidate) {
                    return Ok(candidate);
                }
                m &= m - 1;
            }
            if first_empty.is_none()
                && let Some(slot) = g.header.first_empty()
            {
                first_empty = Some((seq.idx, slot, seq.depth));
            }
            if !g.header.overflow.may_have_overflow(hash) || step == mask {
                break;
            }
            seq.advance();
        }

        let triple = match first_empty {
            Some(t) => t,
            None => loop {
                seq.advance();
                if let Some(slot) = self.groups[seq.idx].header.first_empty() {
                    break (seq.idx, slot, seq.depth);
                }
            },
        };
        Err(triple)
    }

    #[inline]
    pub(crate) fn commit_insert(
        &mut self,
        (ins_group, ins_slot, ins_depth): (usize, usize, usize),
        hash: u64,
        new_id: u32,
    ) {
        if ins_depth > 0 {
            let mask = self.groups.len() - 1;
            let mut walk = ProbeSeq::new(hash, self.shift, mask);
            for _ in 0..ins_depth {
                self.groups[walk.idx].header.overflow.inc(hash);
                walk.advance();
            }
        }
        let target = &mut self.groups[ins_group];
        target.header.set_occupied(ins_slot, hash);
        target.ids[ins_slot] = new_id;
        self.len += 1;
    }

    /// Fallibly interns an item stored in external context `ctx` without borrow conflicts.
    #[inline]
    pub fn try_intern_in<C: ?Sized, E>(
        &mut self,
        ctx: &mut C,
        hash: u64,
        mut eq_id: impl FnMut(&C, u32) -> bool,
        alloc_id: impl FnOnce(&mut C) -> Result<u32, E>,
        rehash_of: impl Fn(&C, u32) -> u64,
    ) -> Result<u32, E> {
        let slot = {
            let ctx_ref: &C = &*ctx;
            self.probe_slot(hash, |id| eq_id(ctx_ref, id), |id| rehash_of(ctx_ref, id))
        };
        match slot {
            Ok(existing) => Ok(existing),
            Err(ins) => {
                let new_id = alloc_id(ctx)?;
                self.commit_insert(ins, hash, new_id);
                Ok(new_id)
            }
        }
    }

    /// Infallible convenience wrapper around [`Self::try_intern_in`].
    #[inline]
    pub fn intern_in<C: ?Sized>(
        &mut self,
        ctx: &mut C,
        hash: u64,
        eq_id: impl FnMut(&C, u32) -> bool,
        alloc_id: impl FnOnce(&mut C) -> u32,
        rehash_of: impl Fn(&C, u32) -> u64,
    ) -> u32 {
        match self.try_intern_in::<C, core::convert::Infallible>(
            ctx,
            hash,
            eq_id,
            |c| Ok(alloc_id(c)),
            rehash_of,
        ) {
            Ok(id) => id,
            Err(never) => match never {},
        }
    }

    /// Unchecked insertion of `(hash, id)` known not to exist in the table yet.
    #[inline]
    pub fn insert_unique(&mut self, hash: u64, id: u32, rehash_of: impl Fn(u32) -> u64) {
        if self.len >= self.max_len {
            self.grow(rehash_of);
        }
        self.insert_unique_no_grow(hash, id);
    }

    #[inline]
    fn insert_unique_no_grow(&mut self, hash: u64, id: u32) {
        let mask = self.groups.len() - 1;
        let mut seq = ProbeSeq::new(hash, self.shift, mask);
        loop {
            if let Some(slot) = self.groups[seq.idx].header.first_empty() {
                self.groups[seq.idx].header.set_occupied(slot, hash);
                self.groups[seq.idx].ids[slot] = id;
                self.len += 1;
                return;
            }
            self.groups[seq.idx].header.overflow.inc(hash);
            seq.advance();
        }
    }

    /// Removes `target_id` (with known `hash`) in O(1) without tombstones,
    /// healing predecessor `OverflowFilter` counters along the probe chain.
    #[inline]
    pub fn remove_id(&mut self, hash: u64, target_id: u32) -> bool {
        if self.len == 0 {
            return false;
        }
        let mask = self.groups.len() - 1;
        let mut seq = ProbeSeq::new(hash, self.shift, mask);
        for step in 0..=mask {
            let g = &self.groups[seq.idx];
            let mut m = g.header.match_tag_swar(hash);
            while m != 0 {
                let slot = m.trailing_zeros() as usize;
                if g.ids[slot] == target_id {
                    self.groups[seq.idx].header.set_empty(slot);
                    if seq.depth > 0 {
                        let mut walk = ProbeSeq::new(hash, self.shift, mask);
                        for _ in 0..seq.depth {
                            self.groups[walk.idx].header.overflow.dec(hash);
                            walk.advance();
                        }
                    }
                    self.len -= 1;
                    return true;
                }
                m &= m - 1;
            }
            if !g.header.overflow.may_have_overflow(hash) || step == mask {
                return false;
            }
            seq.advance();
        }
        false
    }

    /// Replaces `old_id` (having `hash`) with `new_id` in place after an entry index shift.
    #[inline]
    pub fn replace_id(&mut self, hash: u64, old_id: u32, new_id: u32) -> bool {
        if self.len == 0 {
            return false;
        }
        let mask = self.groups.len() - 1;
        let mut seq = ProbeSeq::new(hash, self.shift, mask);
        for step in 0..=mask {
            let g = &mut self.groups[seq.idx];
            let mut m = g.header.match_tag_swar(hash);
            while m != 0 {
                let slot = m.trailing_zeros() as usize;
                if g.ids[slot] == old_id {
                    g.ids[slot] = new_id;
                    return true;
                }
                m &= m - 1;
            }
            if !g.header.overflow.may_have_overflow(hash) || step == mask {
                return false;
            }
            seq.advance();
        }
        false
    }

    #[cold]
    fn grow(&mut self, rehash_of: impl Fn(u32) -> u64) {
        let new_groups = if self.groups.is_empty() {
            2
        } else {
            self.groups.len() * 2
        };
        let old_groups =
            core::mem::replace(&mut self.groups, vec![IndexedGroup::default(); new_groups]);
        self.shift = 64 - new_groups.trailing_zeros();
        self.max_len = max_len_for_groups(new_groups);
        self.len = 0;

        for g in &old_groups {
            let mut occ = g.header.match_occupied_swar();
            while occ != 0 {
                let slot = occ.trailing_zeros() as usize;
                let id = g.ids[slot];
                self.insert_unique_no_grow(rehash_of(id), id);
                occ &= occ - 1;
            }
        }
    }
}

#[inline]
const fn id_slots_for(elements: usize) -> usize {
    let min_slots = (elements * 4).div_ceil(3);
    let s = if min_slots <= 16 {
        16
    } else {
        min_slots.next_power_of_two()
    };
    assert!(
        s <= (1usize << 30),
        "stria::IdTable capacity exceeds 28-bit ID limit"
    );
    s
}

/// Packed `u64` (`36-bit` upper hash tag + `28-bit` `id + 1`) arena hash-consing table.
///
/// Unlike [`InternTable`], every occupied `u64` slot retains the upper 36 bits of its
/// hash, enabling zero-callback O(N) `grow()` without walking variable-length DAG spines
/// and filtering `1 - 2^-36` of non-matching slots before touching the external arena.
#[derive(Clone, Debug)]
pub struct IdTable {
    slots: Vec<u64>,
    len: usize,
    max_len: usize,
    shift: u32,
}

impl Default for IdTable {
    fn default() -> Self {
        Self::new()
    }
}

impl IdTable {
    /// Creates an empty [`IdTable`] without heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            max_len: 0,
            shift: 63,
        }
    }

    /// Creates an [`IdTable`] pre-sized for `capacity` entries (`75%` max load).
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        if capacity == 0 {
            return Self::new();
        }
        let n = id_slots_for(capacity);
        Self {
            slots: vec![0u64; n],
            len: 0,
            max_len: (n * 3) >> 2,
            shift: 64 - n.trailing_zeros(),
        }
    }

    /// Number of interned IDs currently stored.
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when empty.
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total heap bytes allocated by the backing `u64` slot array.
    #[inline(always)]
    pub fn allocated_bytes(&self) -> usize {
        self.slots.capacity() * core::mem::size_of::<u64>()
    }

    /// Clears all slots in place without freeing the backing buffer.
    #[inline]
    pub fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill(0);
            self.len = 0;
        }
    }

    /// Clears all slots, shrinking back to `keep_capacity` if overgrown.
    #[inline]
    pub fn clear_shrinking(&mut self, keep_capacity: usize) {
        if self.slots.len() > id_slots_for(keep_capacity) {
            *self = Self::with_capacity(keep_capacity);
        } else {
            self.clear();
        }
    }

    /// Looks up an existing `u32` ID (`< 2^28 - 1`) matching `hash` and `eq_id`.
    #[inline]
    pub fn find_id(&self, hash: u64, mut eq_id: impl FnMut(u32) -> bool) -> Option<u32> {
        let n = self.slots.len();
        if self.len == 0 || n == 0 {
            return None;
        }
        let tag = hash & !ID_MASK;
        let mask = n - 1;
        let mut idx = ((hash >> self.shift) as usize) & mask;
        let mut step = 0usize;
        loop {
            let e = self.slots[idx];
            if e == 0 {
                return None;
            }
            let diff = e ^ tag;
            if diff <= ID_MASK {
                let candidate = (diff as u32) - 1;
                if eq_id(candidate) {
                    return Some(candidate);
                }
            }
            step += 1;
            idx = idx.wrapping_add(step) & mask;
        }
    }

    /// Fallibly interns an item stored in external context `ctx` in a single probe pass.
    #[inline]
    pub fn try_intern_in<C: ?Sized, E>(
        &mut self,
        ctx: &mut C,
        hash: u64,
        mut eq_id: impl FnMut(&C, u32) -> bool,
        alloc_id: impl FnOnce(&mut C) -> Result<u32, E>,
    ) -> Result<u32, E> {
        if self.len >= self.max_len {
            self.grow();
        }
        let tag = hash & !ID_MASK;
        let mask = self.slots.len() - 1;
        let mut idx = ((hash >> self.shift) as usize) & mask;
        let mut step = 0usize;
        let ins_idx = loop {
            let e = self.slots[idx];
            if e == 0 {
                break idx;
            }
            let diff = e ^ tag;
            if diff <= ID_MASK {
                let candidate = (diff as u32) - 1;
                if eq_id(&*ctx, candidate) {
                    return Ok(candidate);
                }
            }
            step += 1;
            idx = idx.wrapping_add(step) & mask;
        };
        let new_id = alloc_id(ctx)?;
        assert!(
            (new_id as u64) < ID_MASK,
            "stria::IdTable ID exceeds 28-bit limit"
        );
        self.slots[ins_idx] = tag | ((new_id as u64) + 1);
        self.len += 1;
        Ok(new_id)
    }

    /// Infallible convenience wrapper around [`Self::try_intern_in`].
    #[inline]
    pub fn intern_in<C: ?Sized>(
        &mut self,
        ctx: &mut C,
        hash: u64,
        eq_id: impl FnMut(&C, u32) -> bool,
        alloc_id: impl FnOnce(&mut C) -> u32,
    ) -> u32 {
        match self
            .try_intern_in::<C, core::convert::Infallible>(ctx, hash, eq_id, |c| Ok(alloc_id(c)))
        {
            Ok(id) => id,
            Err(never) => match never {},
        }
    }

    /// Unchecked insertion of `(hash, id)` known not to exist in the table yet.
    #[inline]
    pub fn insert_unique(&mut self, hash: u64, id: u32) {
        assert!(
            (id as u64) < ID_MASK,
            "stria::IdTable ID exceeds 28-bit limit"
        );
        if self.len >= self.max_len {
            self.grow();
        }
        self.insert_raw((hash & !ID_MASK) | ((id as u64) + 1));
        self.len += 1;
    }

    #[inline]
    fn insert_raw(&mut self, entry: u64) {
        let mask = self.slots.len() - 1;
        let mut idx = ((entry >> self.shift) as usize) & mask;
        let mut step = 0usize;
        loop {
            if self.slots[idx] == 0 {
                self.slots[idx] = entry;
                return;
            }
            step += 1;
            idx = idx.wrapping_add(step) & mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_len = if self.slots.is_empty() {
            16
        } else {
            self.slots.len() * 2
        };
        assert!(
            new_len <= (1usize << 30),
            "stria::IdTable capacity exceeds 28-bit ID limit"
        );
        let old = core::mem::replace(&mut self.slots, vec![0u64; new_len]);
        self.shift = 64 - new_len.trailing_zeros();
        self.max_len = (new_len * 3) >> 2;
        for e in old {
            if e != 0 {
                self.insert_raw(e);
            }
        }
    }
}
