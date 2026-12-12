// SPDX-License-Identifier: BSD-2-Clause
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

//! Single-cache-line hash tables, insertion-ordered maps, external-arena
//! interning index tables, O(1)-reset epoch caches, and self-healing counting
//! overflow filters.
//!
//! # Architecture & Interface Contract
//!
//! - [`InternTable`]: 64-byte cache-line `IndexedGroup` engine (`16B` SWAR
//!   `TagHeader` with 12 `h2` control tags + 32-bit self-healing
//!   [`OverflowFilter`] + 12 `u32` external indices; `5.33 B/slot`).
//! - [`IdTable`]: packed `u64` (`36-bit` upper hash tag + `28-bit` ID) table
//!   with zero-callback O(N) `grow()` for variable-length DAG / NbE nodes.
//! - [`FlatMap`], [`FlatSet`], and [`EpochCache`]: dense key/value containers
//!   with tombstone-free deletion and 2-way bounded epoch memoization.
//! - [`OrderedMap`] and [`OrderedSet`]: strict insertion-ordered containers
//!   with contiguous `as_slice()` storage and structural `version_tag()`.

extern crate alloc;

pub mod flat_map;
pub mod group;
pub mod hash;
pub mod intern;
pub mod ordered_map;

pub use fearless_simd::Level;
pub use flat_map::{EpochCache, FlatMap, FlatSet, WordMap};
pub use group::{GROUP_SLOTS, IndexedGroup, OverflowFilter, TagHeader};
pub use hash::{
    StriaHash, hash_bytes, hash_u32_pair_slices, hash_u32x2, hash_u32x3, hash_u64_pair, mix64,
};
pub use intern::{IdTable, InternTable};
pub use ordered_map::{OrderedMap, OrderedSet};

/// Detects the strongest available [`fearless_simd::Level`] (`std` runtime
/// detection on x86_64, static NEON on `aarch64`, or baseline fallback in `no_std`).
#[inline(always)]
pub fn default_simd_level() -> Level {
    Level::try_detect().unwrap_or_else(Level::baseline)
}
