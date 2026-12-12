// SPDX-License-Identifier: BSD-2-Clause

//! Dense `FlatMap<K, V>`, `FlatSet<K>`, and O(1)-reset 2-way `EpochCache<K, V>`.

use alloc::vec;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::hash::Hash;

use crate::hash::{StriaHash, mix64};
use crate::intern::InternTable;

#[derive(Clone, Debug)]
struct Entry<K, V> {
    hash: u64,
    key: K,
    value: V,
}

/// Cache-friendly hash map pairing [`InternTable`] (`64B` index groups)
/// with contiguous `(hash, K, V)` storage for fast iteration and zero tombstones.
#[derive(Clone, Debug)]
pub struct FlatMap<K, V> {
    index: InternTable,
    entries: Vec<Entry<K, V>>,
}

impl<K, V> Default for FlatMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> FlatMap<K, V> {
    /// Creates an empty [`FlatMap`].
    #[inline]
    pub fn new() -> Self {
        Self {
            index: InternTable::new(),
            entries: Vec::new(),
        }
    }

    /// Creates a [`FlatMap`] with pre-allocated capacity.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            index: InternTable::with_capacity(capacity),
            entries: Vec::with_capacity(capacity),
        }
    }

    /// Number of key-value pairs in the map.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when empty.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total heap bytes allocated by the index and entry storage.
    #[inline(always)]
    pub fn allocated_bytes(&self) -> usize {
        self.index.allocated_bytes() + self.entries.capacity() * core::mem::size_of::<Entry<K, V>>()
    }

    /// Clears all entries while retaining backing capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.index.clear();
        self.entries.clear();
    }

    /// Iterates over `(&K, &V)` in dense storage order.
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&K, &V)> + DoubleEndedIterator {
        self.entries.iter().map(|e| (&e.key, &e.value))
    }

    /// Iterates over `(&K, &mut V)` in dense storage order.
    #[inline]
    pub fn iter_mut(
        &mut self,
    ) -> impl ExactSizeIterator<Item = (&K, &mut V)> + DoubleEndedIterator {
        self.entries.iter_mut().map(|e| (&e.key, &mut e.value))
    }
}

impl<K: Eq + Hash, V> FlatMap<K, V> {
    /// Looks up a shared reference to the value associated with `key`.
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let hash = StriaHash::hash_one(key);
        let id = self
            .index
            .find_id(hash, |idx| self.entries[idx as usize].key.borrow() == key)?;
        Some(&self.entries[id as usize].value)
    }

    /// Looks up a mutable reference to the value associated with `key`.
    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let hash = StriaHash::hash_one(key);
        let id = self
            .index
            .find_id(hash, |idx| self.entries[idx as usize].key.borrow() == key)?;
        Some(&mut self.entries[id as usize].value)
    }

    /// Returns `true` if `key` is present.
    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.get(key).is_some()
    }

    /// Inserts `(key, value)` in a single probe pass, returning the previous value if `key` existed.
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let hash = StriaHash::hash_one(&key);
        let slot = {
            let entries = &self.entries;
            self.index.probe_slot(
                hash,
                |idx| entries[idx as usize].key == key,
                |idx| entries[idx as usize].hash,
            )
        };
        match slot {
            Ok(existing_id) => Some(core::mem::replace(
                &mut self.entries[existing_id as usize].value,
                value,
            )),
            Err(ins) => {
                let new_id = u32::try_from(self.entries.len())
                    .expect("stria::FlatMap capacity exceeds u32::MAX");
                self.entries.push(Entry { hash, key, value });
                self.index.commit_insert(ins, hash, new_id);
                None
            }
        }
    }

    /// Returns a mutable reference to the value for `key`, computing `default()` in a single probe on miss.
    #[inline]
    pub fn get_or_insert_with(&mut self, key: K, default: impl FnOnce() -> V) -> &mut V {
        let hash = StriaHash::hash_one(&key);
        let slot = {
            let entries = &self.entries;
            self.index.probe_slot(
                hash,
                |idx| entries[idx as usize].key == key,
                |idx| entries[idx as usize].hash,
            )
        };
        let idx = match slot {
            Ok(existing_id) => existing_id as usize,
            Err(ins) => {
                let new_id = u32::try_from(self.entries.len())
                    .expect("stria::FlatMap capacity exceeds u32::MAX");
                self.entries.push(Entry {
                    hash,
                    key,
                    value: default(),
                });
                self.index.commit_insert(ins, hash, new_id);
                new_id as usize
            }
        };
        &mut self.entries[idx].value
    }

    /// Removes `key` without leaving tombstones (`swap_remove` + index patch).
    #[inline]
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let hash = StriaHash::hash_one(key);
        let id = self
            .index
            .find_id(hash, |idx| self.entries[idx as usize].key.borrow() == key)?;
        let removed_ok = self.index.remove_id(hash, id);
        debug_assert!(removed_ok);
        let last_id = (self.entries.len() - 1) as u32;
        let removed = self.entries.swap_remove(id as usize);
        if id != last_id {
            let moved_hash = self.entries[id as usize].hash;
            let patched = self.index.replace_id(moved_hash, last_id, id);
            debug_assert!(patched);
        }
        Some(removed.value)
    }
}

impl<K: Eq + Hash, V: PartialEq> PartialEq for FlatMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

impl<K: Eq + Hash, V: Eq> Eq for FlatMap<K, V> {}

impl<K: Eq + Hash, V> FromIterator<(K, V)> for FlatMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let mut map = Self::with_capacity(lower);
        for (k, v) in iter {
            map.insert(k, v);
        }
        map
    }
}

/// Zero-value-overhead hash set backed by `FlatMap<K, ()>`.
#[derive(Clone, Debug)]
pub struct FlatSet<K> {
    map: FlatMap<K, ()>,
}

impl<K> Default for FlatSet<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K> FlatSet<K> {
    /// Creates an empty [`FlatSet`].
    #[inline]
    pub fn new() -> Self {
        Self {
            map: FlatMap::new(),
        }
    }

    /// Creates a [`FlatSet`] with pre-allocated capacity.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            map: FlatMap::with_capacity(capacity),
        }
    }

    /// Number of elements in the set.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns `true` when empty.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Total heap bytes allocated by the set.
    #[inline(always)]
    pub fn allocated_bytes(&self) -> usize {
        self.map.allocated_bytes()
    }

    /// Clears all elements while retaining capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.map.clear();
    }

    /// Iterates over `&K` in dense insertion/swap order.
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &K> + DoubleEndedIterator {
        self.map.iter().map(|(k, ())| k)
    }
}

impl<K: Eq + Hash> FlatSet<K> {
    /// Returns `true` if `value` is in the set.
    #[inline]
    pub fn contains<Q>(&self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.map.contains_key(value)
    }

    /// Inserts `value`, returning `true` if it was newly added.
    #[inline]
    pub fn insert(&mut self, value: K) -> bool {
        self.map.insert(value, ()).is_none()
    }

    /// Removes `value`, returning `true` if it was present.
    #[inline]
    pub fn remove<Q>(&mut self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.map.remove(value).is_some()
    }
}

impl<K: Eq + Hash> PartialEq for FlatSet<K> {
    fn eq(&self, other: &Self) -> bool {
        self.map == other.map
    }
}

impl<K: Eq + Hash> Eq for FlatSet<K> {}

impl<K: Eq + Hash> FromIterator<K> for FlatSet<K> {
    fn from_iter<I: IntoIterator<Item = K>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let mut set = Self::with_capacity(lower);
        for k in iter {
            set.insert(k);
        }
        set
    }
}

const EPOCH_MASK: u32 = 0x0FFF;
const MIN_ACTIVE_SLOTS: usize = 256;

#[derive(Clone, Copy, Debug, Default)]
struct CacheSlot<K, V> {
    stamp: u32,
    key: K,
    val: V,
}

/// Adaptive direct-mapped memoization cache with O(1) epoch `clear()` and 20-bit tag check.
#[derive(Clone, Debug)]
pub struct EpochCache<K, V> {
    slots: Vec<CacheSlot<K, V>>,
    active: usize,
    max_slots: usize,
    live: usize,
    grow_at: usize,
    shift: u32,
    epoch: u32,
}

impl<K: Copy + Default, V: Copy + Default> Default for EpochCache<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Copy + Default, V: Copy + Default> EpochCache<K, V> {
    /// Creates a disabled 0-capacity [`EpochCache`] without heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            active: 0,
            max_slots: 0,
            live: 0,
            grow_at: 0,
            shift: 63,
            epoch: 1,
        }
    }

    /// Creates an adaptive [`EpochCache`] bounded at `slots` rounded up to a power of two (`<= 2^20`).
    #[inline]
    pub fn with_capacity(slots: usize) -> Self {
        if slots == 0 {
            return Self::new();
        }
        Self {
            slots: Vec::new(),
            active: 0,
            max_slots: slots.max(4).next_power_of_two().min(1 << 20),
            live: 0,
            grow_at: 0,
            shift: 63,
            epoch: 1,
        }
    }

    /// Total heap bytes allocated by the cache slot buffer.
    #[inline(always)]
    pub fn allocated_bytes(&self) -> usize {
        self.slots.capacity() * core::mem::size_of::<CacheSlot<K, V>>()
    }

    /// Invalidates all cached entries in O(1) by advancing the 12-bit active epoch
    /// and snapping the active probe window back to `MIN_ACTIVE_SLOTS`.
    #[inline(always)]
    pub fn clear(&mut self) {
        if self.live > 0 {
            self.epoch = (self.epoch + 1) & EPOCH_MASK;
            if self.epoch == 0 {
                for s in &mut self.slots {
                    s.stamp = 0;
                }
                self.epoch = 1;
            }
            self.live = 0;
            if self.active > 0 {
                let base = self.max_slots.min(MIN_ACTIVE_SLOTS);
                self.active = base;
                self.shift = 64 - base.trailing_zeros();
                self.grow_at = if base < self.max_slots {
                    base >> 1
                } else {
                    usize::MAX
                };
            }
        }
    }

    #[cold]
    fn grow(&mut self) {
        let old_active = self.active;
        let n = if old_active == 0 {
            self.max_slots.min(MIN_ACTIVE_SLOTS)
        } else {
            (old_active * 2).min(self.max_slots)
        };
        if self.slots.len() < n {
            self.slots.resize(n, CacheSlot::default());
        }
        self.active = n;
        self.shift = 64 - n.trailing_zeros();
        self.grow_at = if n < self.max_slots {
            n >> 1
        } else {
            usize::MAX
        };
        if old_active > 0 && n > old_active {
            let rshift = self.shift - 44;
            for old_idx in (0..old_active).rev() {
                let s = self.slots[old_idx];
                if (s.stamp & EPOCH_MASK) == self.epoch {
                    let dst_idx = ((s.stamp >> 12) >> rshift) as usize;
                    if dst_idx != old_idx {
                        self.slots[dst_idx] = s;
                        self.slots[old_idx].stamp = 0;
                    }
                }
            }
        }
    }
}

impl<K: Copy + Default + Eq, V: Copy + Default> EpochCache<K, V> {
    /// Clears in O(1), or drops backing storage if grown past `max_keep_slots`.
    #[inline]
    pub fn clear_shrinking(&mut self, max_keep_slots: usize) {
        if self.slots.len() > max_keep_slots {
            self.slots = Vec::new();
            self.active = 0;
            self.live = 0;
            self.grow_at = 0;
            self.shift = 63;
        } else {
            self.clear();
        }
    }

    /// Looks up `key` using a caller-computed 64-bit `hash`.
    #[inline(always)]
    pub fn get_with_hash(&self, hash: u64, key: K) -> Option<V> {
        let n = self.active;
        if self.live == 0 || n == 0 {
            return None;
        }
        let h20 = (hash >> 44) as u32;
        let s = &self.slots[((hash >> self.shift) as usize) & (n - 1)];
        (s.stamp == ((h20 << 12) | self.epoch) && s.key == key).then_some(s.val)
    }

    /// Inserts `(key, val)` using a caller-computed 64-bit `hash`.
    #[inline(always)]
    pub fn insert_with_hash(&mut self, hash: u64, key: K, val: V) {
        if self.max_slots == 0 {
            return;
        }
        if self.live >= self.grow_at {
            self.grow();
        }
        let n = self.active;
        if n == 0 {
            return;
        }
        let h20 = (hash >> 44) as u32;
        let s = &mut self.slots[((hash >> self.shift) as usize) & (n - 1)];
        self.live += usize::from((s.stamp & EPOCH_MASK) != self.epoch);
        *s = CacheSlot {
            stamp: (h20 << 12) | self.epoch,
            key,
            val,
        };
    }
}

impl<K: Copy + Default + Eq + Hash, V: Copy + Default> EpochCache<K, V> {
    /// Looks up `key` hashed via [`StriaHash`].
    #[inline(always)]
    pub fn get(&self, key: K) -> Option<V> {
        self.get_with_hash(StriaHash::hash_one(&key), key)
    }

    /// Inserts `(key, val)` hashed via [`StriaHash`].
    #[inline(always)]
    pub fn insert(&mut self, key: K, val: V) {
        self.insert_with_hash(StriaHash::hash_one(&key), key, val);
    }
}

/// Single-array flat open-addressed `u64 -> V` hash map (`u64::MAX` reserved empty sentinel).
///
/// Designed for hot integer/packed-pair lookups without deletion, probing a single contiguous
/// `(u64, V)` array directly in L1/L2 cache with zero index-to-entry indirection.
#[derive(Clone, Debug)]
pub struct WordMap<V> {
    slots: Vec<(u64, V)>,
    len: usize,
    max_len: usize,
    shift: u32,
}

impl<V: Clone + Default> Default for WordMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Clone + Default> WordMap<V> {
    /// Creates an empty [`WordMap`] without heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            max_len: 0,
            shift: 63,
        }
    }

    /// Creates a [`WordMap`] pre-sized for `capacity` entries (`75%` max load).
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        if capacity == 0 {
            return Self::new();
        }
        let n = ((capacity * 4).div_ceil(3)).max(16).next_power_of_two();
        Self {
            slots: vec![(u64::MAX, V::default()); n],
            len: 0,
            max_len: (n * 3) >> 2,
            shift: 64 - n.trailing_zeros(),
        }
    }

    /// Number of stored entries.
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when empty.
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total heap bytes allocated by the slot buffer.
    #[inline(always)]
    pub fn allocated_bytes(&self) -> usize {
        self.slots.capacity() * core::mem::size_of::<(u64, V)>()
    }

    /// Clears all slots in place without freeing the backing buffer.
    #[inline]
    pub fn clear(&mut self) {
        if self.len > 0 {
            for s in &mut self.slots {
                s.0 = u64::MAX;
            }
            self.len = 0;
        }
    }

    /// Clears all slots, shrinking back to `keep_capacity` if overgrown.
    #[inline]
    pub fn clear_shrinking(&mut self, keep_capacity: usize) {
        let target = ((keep_capacity * 4).div_ceil(3))
            .max(16)
            .next_power_of_two();
        if self.slots.len() > target {
            *self = Self::with_capacity(keep_capacity);
        } else {
            self.clear();
        }
    }

    /// Looks up a shared reference to the value for `key` (`key != u64::MAX`).
    #[inline(always)]
    pub fn get(&self, key: u64) -> Option<&V> {
        self.get_with_hash(mix64(key), key)
    }

    /// Looks up `key` using a precomputed `mix64(key)` `hash`.
    #[inline(always)]
    pub fn get_with_hash(&self, hash: u64, key: u64) -> Option<&V> {
        let n = self.slots.len();
        if self.len == 0 || n == 0 {
            return None;
        }
        let mask = n - 1;
        let mut idx = ((hash >> self.shift) as usize) & mask;
        loop {
            let s = &self.slots[idx];
            if s.0 == key {
                return Some(&s.1);
            }
            if s.0 == u64::MAX {
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Looks up a mutable reference to the value for `key` (`key != u64::MAX`).
    #[inline(always)]
    pub fn get_mut(&mut self, key: u64) -> Option<&mut V> {
        let n = self.slots.len();
        if self.len == 0 || n == 0 {
            return None;
        }
        let mask = n - 1;
        let mut idx = ((mix64(key) >> self.shift) as usize) & mask;
        loop {
            let k = self.slots[idx].0;
            if k == key {
                return Some(&mut self.slots[idx].1);
            }
            if k == u64::MAX {
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Inserts `(key, val)` (`key != u64::MAX`), returning any previous value.
    #[inline(always)]
    pub fn insert(&mut self, key: u64, val: V) -> Option<V> {
        self.insert_with_hash(mix64(key), key, val)
    }

    /// Inserts `(key, val)` using a precomputed `mix64(key)` `hash`.
    #[inline]
    pub fn insert_with_hash(&mut self, hash: u64, key: u64, val: V) -> Option<V> {
        debug_assert!(key != u64::MAX);
        if self.len >= self.max_len {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut idx = ((hash >> self.shift) as usize) & mask;
        loop {
            let k = self.slots[idx].0;
            if k == key {
                return Some(core::mem::replace(&mut self.slots[idx].1, val));
            }
            if k == u64::MAX {
                self.slots[idx] = (key, val);
                self.len += 1;
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Returns a mutable reference to `key`'s value, inserting `default()` on miss.
    #[inline(always)]
    pub fn get_or_insert_with(&mut self, key: u64, default: impl FnOnce() -> V) -> &mut V {
        self.get_or_insert_with_hash(mix64(key), key, default)
    }

    /// Returns a mutable reference to `key`'s value using precomputed `mix64(key)` `hash`.
    #[inline]
    pub fn get_or_insert_with_hash(
        &mut self,
        hash: u64,
        key: u64,
        default: impl FnOnce() -> V,
    ) -> &mut V {
        debug_assert!(key != u64::MAX);
        if self.len >= self.max_len {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut idx = ((hash >> self.shift) as usize) & mask;
        loop {
            let k = self.slots[idx].0;
            if k == key {
                return &mut self.slots[idx].1;
            }
            if k == u64::MAX {
                self.slots[idx] = (key, default());
                self.len += 1;
                return &mut self.slots[idx].1;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_len = if self.slots.is_empty() {
            16
        } else {
            self.slots.len() * 2
        };
        let old = core::mem::replace(&mut self.slots, vec![(u64::MAX, V::default()); new_len]);
        self.shift = 64 - new_len.trailing_zeros();
        self.max_len = (new_len * 3) >> 2;
        let mask = new_len - 1;
        for (k, v) in old {
            if k != u64::MAX {
                let mut idx = ((mix64(k) >> self.shift) as usize) & mask;
                while self.slots[idx].0 != u64::MAX {
                    idx = (idx + 1) & mask;
                }
                self.slots[idx] = (k, v);
            }
        }
    }
}
