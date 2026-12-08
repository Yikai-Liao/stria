// SPDX-License-Identifier: BSD-2-Clause

//! Insertion-ordered `OrderedMap<K, V>` and `OrderedSet<K>` built on [`InternTable`].
//!
//! Matches C++ `stria::ordered_map` semantics under `#![forbid(unsafe_code)]`:
//! - Strict Python 3.7+ insertion order over a contiguous dense `EntryLog` (`as_slice()`).
//! - Monotonic structural [`OrderedMap::version_tag`]: incremented on new key insertion,
//!   erasure of an existing key, and non-empty `clear()`, while overwriting an existing
//!   key's value in place preserves both insertion order and `version_tag()`.

use alloc::vec::Vec;
use core::borrow::Borrow;
use core::hash::Hash;

use crate::hash::StriaHash;
use crate::intern::InternTable;

#[derive(Clone, Debug)]
struct EntryLog<T> {
    entries: Vec<T>,
    hashes: Vec<u64>,
}

impl<T> EntryLog<T> {
    #[inline]
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            hashes: Vec::new(),
        }
    }

    #[inline]
    fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            hashes: Vec::with_capacity(capacity),
        }
    }
}

#[derive(Clone, Debug)]
struct OrderedCore<T> {
    version_tag: u64,
    index: InternTable,
    log: EntryLog<T>,
}

impl<T> OrderedCore<T> {
    #[inline]
    fn new() -> Self {
        Self {
            version_tag: 0,
            index: InternTable::new(),
            log: EntryLog::new(),
        }
    }

    #[inline]
    fn with_capacity(capacity: usize) -> Self {
        Self {
            version_tag: 0,
            index: InternTable::with_capacity(capacity),
            log: EntryLog::with_capacity(capacity),
        }
    }

    #[inline(always)]
    const fn version_tag(&self) -> u64 {
        self.version_tag
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.log.entries.len()
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.log.entries.is_empty()
    }

    #[inline(always)]
    fn as_slice(&self) -> &[T] {
        &self.log.entries
    }

    #[inline]
    fn clear(&mut self) {
        if !self.log.entries.is_empty() {
            self.index.clear();
            self.log.entries.clear();
            self.log.hashes.clear();
            self.version_tag = self.version_tag.wrapping_add(1);
        }
    }

    #[inline]
    fn find_index(&self, hash: u64, mut eq: impl FnMut(&T) -> bool) -> Option<usize> {
        let id = self
            .index
            .find_id(hash, |idx| eq(&self.log.entries[idx as usize]))?;
        Some(id as usize)
    }

    #[inline]
    fn upsert(
        &mut self,
        hash: u64,
        item: T,
        mut eq: impl FnMut(&T, &T) -> bool,
    ) -> Result<usize, (usize, T)> {
        let mut ctx = (&mut self.log, Some(item));
        let id = self.index.intern_in(
            &mut ctx,
            hash,
            |c, idx| {
                let needle = c.1.as_ref().expect("needle present during probe");
                eq(&c.0.entries[idx as usize], needle)
            },
            |c| {
                let val = c.1.take().expect("needle consumed once on miss");
                let next = u32::try_from(c.0.entries.len())
                    .expect("stria::OrderedMap capacity exceeds u32::MAX");
                c.0.entries.push(val);
                c.0.hashes.push(hash);
                next
            },
            |c, idx| c.0.hashes[idx as usize],
        );
        if let Some(uninserted) = ctx.1 {
            Err((id as usize, uninserted))
        } else {
            self.version_tag = self.version_tag.wrapping_add(1);
            Ok(id as usize)
        }
    }

    #[inline]
    fn remove_where(&mut self, hash: u64, mut eq: impl FnMut(&T) -> bool) -> Option<T> {
        let id = self
            .index
            .find_id(hash, |idx| eq(&self.log.entries[idx as usize]))?;
        let removed_ok = self.index.remove_id(hash, id);
        debug_assert!(removed_ok);
        let idx = id as usize;
        let removed = self.log.entries.remove(idx);
        self.log.hashes.remove(idx);
        for new_i in idx..self.log.entries.len() {
            let h = self.log.hashes[new_i];
            let patched = self.index.replace_id(h, (new_i + 1) as u32, new_i as u32);
            debug_assert!(patched);
        }
        self.version_tag = self.version_tag.wrapping_add(1);
        Some(removed)
    }
}

/// Strict insertion-ordered hash map backed by `64B` SIMD [`InternTable`] groups,
/// a contiguous `EntryLog`, and structural [`Self::version_tag`] tracking.
#[derive(Clone, Debug)]
pub struct OrderedMap<K, V> {
    core: OrderedCore<(K, V)>,
}

impl<K, V> Default for OrderedMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> OrderedMap<K, V> {
    /// Creates an empty [`OrderedMap`] with `version_tag() == 0`.
    #[inline]
    pub fn new() -> Self {
        Self {
            core: OrderedCore::new(),
        }
    }

    /// Creates an [`OrderedMap`] with pre-allocated capacity and `version_tag() == 0`.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            core: OrderedCore::with_capacity(capacity),
        }
    }

    /// Monotonic structural version tag for inline-cache validation.
    ///
    /// Incremented on new key insertion, key removal, and non-empty [`Self::clear`].
    /// Overwriting an existing key's mapped value does **not** increment `version_tag()`.
    #[inline(always)]
    pub const fn version_tag(&self) -> u64 {
        self.core.version_tag()
    }

    /// Number of key-value pairs in the map.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.core.len()
    }

    /// Returns `true` when empty.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    /// Contiguous slice of all `(K, V)` pairs in exact insertion order.
    #[inline(always)]
    pub fn as_slice(&self) -> &[(K, V)] {
        self.core.as_slice()
    }

    /// Returns the `(&K, &V)` pair at dense insertion index `index` in O(1).
    #[inline]
    pub fn get_index(&self, index: usize) -> Option<(&K, &V)> {
        self.core.as_slice().get(index).map(|(k, v)| (k, v))
    }

    /// Clears all entries while retaining capacity, bumping [`Self::version_tag`] if non-empty.
    #[inline]
    pub fn clear(&mut self) {
        self.core.clear();
    }

    /// Iterates over `(&K, &V)` in exact insertion order.
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&K, &V)> + DoubleEndedIterator {
        self.core.as_slice().iter().map(|(k, v)| (k, v))
    }

    /// Iterates over `(&K, &mut V)` in exact insertion order without altering [`Self::version_tag`].
    #[inline]
    pub fn iter_mut(
        &mut self,
    ) -> impl ExactSizeIterator<Item = (&K, &mut V)> + DoubleEndedIterator {
        self.core.log.entries.iter_mut().map(|(k, v)| (&*k, v))
    }
}

impl<K: Eq + Hash, V> OrderedMap<K, V> {
    /// Looks up the dense insertion index (`0..len()`) of `key`.
    #[inline]
    pub fn find_index<Q>(&self, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let hash = StriaHash::hash_one(key);
        self.core.find_index(hash, |(k, _)| k.borrow() == key)
    }

    /// Looks up a shared reference to the value associated with `key`.
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let idx = self.find_index(key)?;
        Some(&self.core.log.entries[idx].1)
    }

    /// Looks up a mutable reference to the value associated with `key`
    /// without altering insertion order or [`Self::version_tag`].
    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let idx = self.find_index(key)?;
        Some(&mut self.core.log.entries[idx].1)
    }

    /// Returns `true` if `key` is present.
    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.find_index(key).is_some()
    }

    /// Inserts `(key, value)`.
    ///
    /// - If `key` is new: appends to the end of the insertion log, increments
    ///   [`Self::version_tag`], and returns `None`.
    /// - If `key` already exists: overwrites its value in place, preserves insertion
    ///   order and [`Self::version_tag`], and returns `Some(previous_value)`.
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let hash = StriaHash::hash_one(&key);
        match self
            .core
            .upsert(hash, (key, value), |(ek, _), (nk, _)| ek == nk)
        {
            Ok(_) => None,
            Err((idx, (_, new_value))) => Some(core::mem::replace(
                &mut self.core.log.entries[idx].1,
                new_value,
            )),
        }
    }

    /// Removes `key` while preserving the insertion order of all remaining entries.
    ///
    /// Increments [`Self::version_tag`] if and only if `key` was present.
    #[inline]
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let hash = StriaHash::hash_one(key);
        self.core
            .remove_where(hash, |(k, _)| k.borrow() == key)
            .map(|(_, v)| v)
    }
}

impl<K: Eq + Hash, V: PartialEq> PartialEq for OrderedMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

impl<K: Eq + Hash, V: Eq> Eq for OrderedMap<K, V> {}

impl<K: Eq + Hash, V> FromIterator<(K, V)> for OrderedMap<K, V> {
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

/// Strict insertion-ordered hash set backed by `64B` SIMD [`InternTable`] groups,
/// a contiguous `[K]` slice, and structural [`Self::version_tag`] tracking.
#[derive(Clone, Debug)]
pub struct OrderedSet<K> {
    core: OrderedCore<K>,
}

impl<K> Default for OrderedSet<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K> OrderedSet<K> {
    /// Creates an empty [`OrderedSet`] with `version_tag() == 0`.
    #[inline]
    pub fn new() -> Self {
        Self {
            core: OrderedCore::new(),
        }
    }

    /// Creates an [`OrderedSet`] with pre-allocated capacity and `version_tag() == 0`.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            core: OrderedCore::with_capacity(capacity),
        }
    }

    /// Monotonic structural version tag incremented on new element insertion,
    /// removal of an existing element, and non-empty [`Self::clear`].
    #[inline(always)]
    pub const fn version_tag(&self) -> u64 {
        self.core.version_tag()
    }

    /// Number of elements in the set.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.core.len()
    }

    /// Returns `true` when empty.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    /// Contiguous slice of all elements in exact insertion order.
    #[inline(always)]
    pub fn as_slice(&self) -> &[K] {
        self.core.as_slice()
    }

    /// Returns the element at dense insertion index `index` in O(1).
    #[inline]
    pub fn get_index(&self, index: usize) -> Option<&K> {
        self.core.as_slice().get(index)
    }

    /// Clears all elements while retaining capacity, bumping [`Self::version_tag`] if non-empty.
    #[inline]
    pub fn clear(&mut self) {
        self.core.clear();
    }

    /// Iterates over `&K` in exact insertion order.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, K> {
        self.core.as_slice().iter()
    }
}

impl<K: Eq + Hash> OrderedSet<K> {
    /// Looks up the dense insertion index (`0..len()`) of `value`.
    #[inline]
    pub fn find_index<Q>(&self, value: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let hash = StriaHash::hash_one(value);
        self.core.find_index(hash, |k| k.borrow() == value)
    }

    /// Looks up a shared reference to the stored element matching `value`.
    #[inline]
    pub fn get<Q>(&self, value: &Q) -> Option<&K>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let idx = self.find_index(value)?;
        Some(&self.core.log.entries[idx])
    }

    /// Returns `true` if `value` is in the set.
    #[inline]
    pub fn contains<Q>(&self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.find_index(value).is_some()
    }

    /// Inserts `value`, returning `true` (and bumping [`Self::version_tag`]) only if newly added.
    #[inline]
    pub fn insert(&mut self, value: K) -> bool {
        let hash = StriaHash::hash_one(&value);
        self.core
            .upsert(hash, value, |existing, needle| existing == needle)
            .is_ok()
    }

    /// Removes `value` while preserving insertion order, returning `true` if it was present.
    #[inline]
    pub fn remove<Q>(&mut self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let hash = StriaHash::hash_one(value);
        self.core
            .remove_where(hash, |k| k.borrow() == value)
            .is_some()
    }
}

impl<K: Eq + Hash> PartialEq for OrderedSet<K> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|k| other.contains(k))
    }
}

impl<K: Eq + Hash> Eq for OrderedSet<K> {}

impl<K: Eq + Hash> FromIterator<K> for OrderedSet<K> {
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
