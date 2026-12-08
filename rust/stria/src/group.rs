// SPDX-License-Identifier: BSD-2-Clause

//! 16-byte SIMD `TagHeader`, 32-bit self-healing `OverflowFilter`, and 64-byte
//! single-cache-line `IndexedGroup` powered by `fearless_simd`.

use fearless_simd::prelude::*;
use fearless_simd::{Level, Simd, dispatch, u8x16};

/// Usable slots per 64-byte [`IndexedGroup`] (`12 * 1B ctrl + 4B filter + 12 * 4B u32 = 64B`).
pub const GROUP_SLOTS: usize = 12;
const SLOT_WINDOW_MASK: u16 = (1u16 << GROUP_SLOTS) - 1;

/// Self-healing 32-bit counting overflow filter: 8 independent 4-bit saturating counters.
///
/// Values `0..=14` track exact overflowed keys for bucket `b = (hash >> 7) & 7`;
/// `15` pins permanently as saturated so deletions never cause false-negative misses.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverflowFilter {
    nibbles: u32,
}

impl OverflowFilter {
    #[inline(always)]
    const fn bucket_shift(hash: u64) -> u32 {
        (((hash >> 7) & 7) as u32) << 2
    }

    /// Returns `true` if any bucket records overflowed probes.
    #[inline(always)]
    pub const fn has_any(self) -> bool {
        self.nibbles != 0
    }

    /// Returns `true` if probes for `hash` may have overflowed past this group.
    #[inline(always)]
    pub const fn may_have_overflow(self, hash: u64) -> bool {
        let shift = Self::bucket_shift(hash);
        ((self.nibbles >> shift) & 0xF) != 0
    }

    /// Increments the 4-bit counter for `hash` (saturating at `15`).
    #[inline(always)]
    pub fn inc(&mut self, hash: u64) {
        let shift = Self::bucket_shift(hash);
        let count = (self.nibbles >> shift) & 0xF;
        if count < 15 {
            self.nibbles += 1u32 << shift;
        }
    }

    /// Decrements the 4-bit counter for `hash` unless already `0` or saturated (`15`).
    #[inline(always)]
    pub fn dec(&mut self, hash: u64) {
        let shift = Self::bucket_shift(hash);
        let count = (self.nibbles >> shift) & 0xF;
        if count > 0 && count < 15 {
            self.nibbles -= 1u32 << shift;
        }
    }

    /// Resets all 8 counters to zero.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.nibbles = 0;
    }
}

/// 16-byte SIMD control header: 12 tag bytes (`0x00` empty, `0x80 | h2` occupied)
/// followed by the 4-byte [`OverflowFilter`].
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct TagHeader {
    ctrl: [u8; GROUP_SLOTS],
    /// Self-healing overflow counter block placed in bytes `12..16` of the 16B vector.
    pub overflow: OverflowFilter,
}

#[inline(always)]
fn simd_eq_mask12<S: Simd>(simd: S, bytes16: &[u8; 16], needle: u8) -> u16 {
    let v = u8x16::from_slice(simd, bytes16);
    let target = u8x16::splat(simd, needle);
    (v.simd_eq(target).to_bitmask() as u16) & SLOT_WINDOW_MASK
}

impl TagHeader {
    /// Encodes the 7-bit `h2` fingerprint into a non-zero occupied tag (`0x80..=0xFF`).
    #[inline(always)]
    pub const fn encode_tag(hash: u64) -> u8 {
        ((hash as u8) & 0x7F) | 0x80
    }

    /// Resets all 12 control tags and the overflow filter to empty.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.ctrl = [0u8; GROUP_SLOTS];
        self.overflow.clear();
    }

    #[inline(always)]
    fn as_simd_block(&self) -> [u8; 16] {
        let mut block = [0u8; 16];
        block[..GROUP_SLOTS].copy_from_slice(&self.ctrl);
        block[GROUP_SLOTS..].copy_from_slice(&self.overflow.nibbles.to_le_bytes());
        block
    }

    /// Returns a 12-bit mask of slots matching `hash`'s occupied `h2` tag.
    #[inline(always)]
    pub fn match_tag(&self, level: Level, hash: u64) -> u16 {
        let block = self.as_simd_block();
        let tag = Self::encode_tag(hash);
        dispatch!(level, simd => simd_eq_mask12(simd, &block, tag))
    }

    /// Returns a 12-bit mask of empty (`0x00`) slots in this group.
    #[inline(always)]
    pub fn match_empty(&self, level: Level) -> u16 {
        let block = self.as_simd_block();
        dispatch!(level, simd => simd_eq_mask12(simd, &block, 0))
    }

    /// Returns a 12-bit mask of occupied slots in this group.
    #[inline(always)]
    pub fn match_occupied(&self, level: Level) -> u16 {
        (!self.match_empty(level)) & SLOT_WINDOW_MASK
    }

    /// Marks `slot` occupied with `hash`'s `h2` tag.
    #[inline(always)]
    pub fn set_occupied(&mut self, slot: usize, hash: u64) {
        self.ctrl[slot] = Self::encode_tag(hash);
    }

    /// Clears `slot` directly to empty (`0x00` — zero tombstones).
    #[inline(always)]
    pub fn set_empty(&mut self, slot: usize) {
        self.ctrl[slot] = 0;
    }
}

/// Exact 64-byte single-cache-line group pairing a 16-byte [`TagHeader`] with
/// 12 `u32` external arena/entry indices (`16 + 48 = 64` bytes).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct IndexedGroup {
    /// 16B SIMD tag + overflow filter header.
    pub header: TagHeader,
    /// 12 `u32` payload indices pointing into an external arena or dense entry log.
    pub ids: [u32; GROUP_SLOTS],
}

impl Default for IndexedGroup {
    #[inline]
    fn default() -> Self {
        Self {
            header: TagHeader::default(),
            ids: [0u32; GROUP_SLOTS],
        }
    }
}

const _: () = assert!(core::mem::size_of::<TagHeader>() == 16);
const _: () = assert!(core::mem::size_of::<IndexedGroup>() == 64);
