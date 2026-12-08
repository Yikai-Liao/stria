// SPDX-License-Identifier: BSD-2-Clause
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

//! Single-cache-line SIMD hash tables, insertion-ordered maps, external-arena
//! interning index tables, and self-healing counting overflow filters built on
//! [`fearless_simd`].
//!
//! # Architecture & Interface Contract
//!
//! - [`InternTable`]: 64-byte cache-line `IndexedGroup` engine (`16B` SIMD
//!   `TagHeader` with 12 `h2` control tags + 32-bit self-healing
//!   [`OverflowFilter`] + 12 `u32` external indices). Serves as the single
//!   probing authority for zero-key-duplication arena hash-consing (5.33 B/slot
//!   table overhead), [`FlatMap`], [`FlatSet`], [`OrderedMap`], and [`OrderedSet`].
//! - [`FlatMap`] and [`FlatSet`]: general key/value and key-only containers
//!   backed by [`InternTable`] + dense entry storage with tombstone-free
//!   deletion (`swap_remove` + overflow decrement).
//! - [`OrderedMap`] and [`OrderedSet`]: strict insertion-ordered containers
//!   backed by [`InternTable`] + contiguous slice-addressable `EntryLog` +
//!   structural [`OrderedMap::version_tag`] tracking.

extern crate alloc;

pub mod flat_map;
pub mod group;
pub mod hash;
pub mod intern;
pub mod ordered_map;

pub use fearless_simd::Level;
pub use flat_map::{FlatMap, FlatSet};
pub use group::{GROUP_SLOTS, IndexedGroup, OverflowFilter, TagHeader};
pub use hash::{StriaHash, hash_bytes, hash_u64_pair, mix64};
pub use intern::InternTable;
pub use ordered_map::{OrderedMap, OrderedSet};

/// Detects the strongest available [`fearless_simd::Level`] (`std` runtime
/// detection on x86_64, static NEON on `aarch64`, or baseline fallback in `no_std`).
#[inline(always)]
pub fn default_simd_level() -> Level {
    Level::try_detect().unwrap_or_else(Level::baseline)
}
