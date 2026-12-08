// SPDX-License-Identifier: BSD-2-Clause

//! Dense `FlatMap<K, V>` and `FlatSet<K>` built directly on [`InternTable`].

use alloc::vec::Vec;
use core::borrow::Borrow;
use core::hash::Hash;

use crate::hash::StriaHash;
use crate::intern::InternTable;

#[derive(Clone, Debug)]
struct Entry<K, V> {
    hash: u64,
    key: K,
    value: V,
}

/// Cache-friendly hash map pairing [`InternTable`] (`64B` SIMD index groups)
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

    /// Inserts `(key, value)`, returning the previous value if `key` existed.
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let hash = StriaHash::hash_one(&key);
        if let Some(existing_id) = self
            .index
            .find_id(hash, |idx| self.entries[idx as usize].key == key)
        {
            return Some(core::mem::replace(
                &mut self.entries[existing_id as usize].value,
                value,
            ));
        }
        let new_id =
            u32::try_from(self.entries.len()).expect("stria::FlatMap capacity exceeds u32::MAX");
        self.entries.push(Entry { hash, key, value });
        let entries_ref = &self.entries;
        self.index
            .insert_unique(hash, new_id, |idx| entries_ref[idx as usize].hash);
        None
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
