// SPDX-License-Identifier: BSD-2-Clause

//! 16-byte `TagHeader`, 32-bit self-healing `OverflowFilter`, and 64-byte
//! single-cache-line `IndexedGroup` with borrow-free 64-bit SWAR tag matching.

use fearless_simd::Level;

/// Usable slots per 64-byte [`IndexedGroup`] (`12 * 1B ctrl + 4B filter + 12 * 4B u32 = 64B`).
pub const GROUP_SLOTS: usize = 12;

const MSB8: u64 = 0x8080_8080_8080_8080;
const LOW7_8: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const MSB4: u64 = 0x0000_0000_8080_8080;
const LOW7_4: u64 = 0x0000_0000_7F7F_7F7F;
const PACK_LO8: u64 = 0x0102_0408_1020_4080;
const PACK_HI4: u64 = 0x0000_0000_0102_0408;

/// Packs the MSB (`0x80`) of 8 bytes in `m0` and 4 bytes in `m1` into a 12-bit slot mask.
///
/// Every pairwise partial-product bit position `8*i + 7*m` (`0 <= i <= 7`, `1 <= m <= 8`)
/// is strictly disjoint (`|m2 - m1| <= 7 < 8`), guaranteeing zero carries across all 64 bits.
#[inline(always)]
const fn pack_msb12(m0: u64, m1: u64) -> u16 {
    (((m0 >> 7).wrapping_mul(PACK_LO8) >> 56) as u16)
        | ((((m1 >> 7).wrapping_mul(PACK_HI4) >> 16) as u16) & 0x0F00)
}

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

/// 16-byte control header: 12 tag bytes (`0x00` empty, `0x80 | h2` occupied)
/// followed by the 4-byte [`OverflowFilter`].
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct TagHeader {
    ctrl: [u8; GROUP_SLOTS],
    /// Self-healing overflow counter block placed in bytes `12..16` of the 16B header.
    pub overflow: OverflowFilter,
}

impl TagHeader {
    /// Encodes the 7-bit `h2` fingerprint into a non-zero occupied tag (`0x80..=0xFF`).
    #[inline(always)]
    pub const fn encode_tag(hash: u64) -> u8 {
        ((hash as u8) & 0x7F) | 0x80
    }

    #[inline(always)]
    const fn load_ctrl_lo(&self) -> u64 {
        u64::from_le_bytes([
            self.ctrl[0],
            self.ctrl[1],
            self.ctrl[2],
            self.ctrl[3],
            self.ctrl[4],
            self.ctrl[5],
            self.ctrl[6],
            self.ctrl[7],
        ])
    }

    #[inline(always)]
    const fn load_ctrl_hi(&self) -> u64 {
        u32::from_le_bytes([self.ctrl[8], self.ctrl[9], self.ctrl[10], self.ctrl[11]]) as u64
    }

    /// Resets all 12 control tags and the overflow filter to empty.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.ctrl = [0u8; GROUP_SLOTS];
        self.overflow.clear();
    }

    /// Returns a 12-bit mask of slots matching `hash`'s occupied `h2` tag using borrow-free SWAR.
    #[inline(always)]
    pub const fn match_tag_swar(&self, hash: u64) -> u16 {
        let s8 = (Self::encode_tag(hash) as u64).wrapping_mul(0x0101_0101_0101_0101);
        let x0 = self.load_ctrl_lo() ^ s8;
        let t0 = (x0 & LOW7_8).wrapping_add(LOW7_8);
        let m0 = (!(t0 | x0)) & MSB8;

        let x1 = self.load_ctrl_hi() ^ (s8 & 0xFFFF_FFFF);
        let t1 = (x1 & LOW7_4).wrapping_add(LOW7_4);
        let m1 = (!(t1 | x1)) & MSB4;
        pack_msb12(m0, m1)
    }

    /// Returns the index (`0..12`) of the first empty (`0x00`) slot in 5 scalar instructions.
    #[inline(always)]
    pub const fn first_empty(&self) -> Option<usize> {
        let m0 = (!self.load_ctrl_lo()) & MSB8;
        if m0 != 0 {
            return Some((m0.trailing_zeros() >> 3) as usize);
        }
        let m1 = (!self.load_ctrl_hi()) & MSB4;
        if m1 != 0 {
            return Some(8 + ((m1.trailing_zeros() >> 3) as usize));
        }
        None
    }

    /// Returns a 12-bit mask of empty (`0x00`) slots in this group.
    #[inline(always)]
    pub const fn match_empty_swar(&self) -> u16 {
        let m0 = (!self.load_ctrl_lo()) & MSB8;
        let m1 = (!self.load_ctrl_hi()) & MSB4;
        pack_msb12(m0, m1)
    }

    /// Returns a 12-bit mask of occupied (`0x80..=0xFF`) slots in this group.
    #[inline(always)]
    pub const fn match_occupied_swar(&self) -> u16 {
        let m0 = self.load_ctrl_lo() & MSB8;
        let m1 = self.load_ctrl_hi() & MSB4;
        pack_msb12(m0, m1)
    }

    /// Returns a 12-bit mask of slots matching `hash`'s occupied `h2` tag.
    #[inline(always)]
    pub fn match_tag(&self, _level: Level, hash: u64) -> u16 {
        self.match_tag_swar(hash)
    }

    /// Returns a 12-bit mask of empty (`0x00`) slots in this group.
    #[inline(always)]
    pub fn match_empty(&self, _level: Level) -> u16 {
        self.match_empty_swar()
    }

    /// Returns a 12-bit mask of occupied slots in this group.
    #[inline(always)]
    pub fn match_occupied(&self, _level: Level) -> u16 {
        self.match_occupied_swar()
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
    /// 16B tag + overflow filter header.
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
