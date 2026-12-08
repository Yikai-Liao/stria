// SPDX-License-Identifier: BSD-2-Clause

//! Avalanching 64-bit hash primitives matching `stria::mix64` and `stria::hash_bytes`.

use core::hash::{Hash, Hasher};

const K_MUL0: u64 = 0xbf58_476d_1ce4_e5b9;
const K_MUL1: u64 = 0x94d0_49bb_1331_11eb;
const K_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// SplitMix64 avalanching finalizer.
#[inline(always)]
pub const fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(K_MUL0);
    x = (x ^ (x >> 27)).wrapping_mul(K_MUL1);
    x ^ (x >> 31)
}

/// Hashes two 64-bit words (such as a `16B` compressed NbE `Value` node) in 4 ALU ops.
#[inline(always)]
pub const fn hash_u64_pair(lo: u64, hi: u64) -> u64 {
    mix64(lo ^ hi.wrapping_mul(K_SEED).rotate_left(29))
}

#[inline(always)]
fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(buf)
}

#[inline(always)]
fn read_u32_le(bytes: &[u8], offset: usize) -> u64 {
    let mut buf = [0u8; 4];
    buf.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(buf) as u64
}

/// Fast deterministic byte-slice hasher with unrolled short-key lanes (`<= 16B`).
#[inline]
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let mut acc = K_SEED ^ (len as u64).wrapping_mul(K_MUL0);
    if len <= 16 {
        if len >= 8 {
            let head = read_u64_le(bytes, 0);
            let tail = read_u64_le(bytes, len - 8);
            return mix64(acc ^ head ^ tail.rotate_left(37));
        }
        if len >= 4 {
            let head = read_u32_le(bytes, 0);
            let tail = read_u32_le(bytes, len - 4);
            return mix64(acc ^ (head << 32) ^ tail);
        }
        if len > 0 {
            let b0 = bytes[0] as u64;
            let b1 = bytes[len >> 1] as u64;
            let b2 = bytes[len - 1] as u64;
            return mix64(acc ^ (b0 << 16) ^ (b1 << 8) ^ b2);
        }
        return mix64(acc);
    }

    let mut offset = 0usize;
    while offset + 16 <= len {
        let w0 = read_u64_le(bytes, offset);
        let w1 = read_u64_le(bytes, offset + 8);
        acc = mix64(acc ^ w0) ^ w1.wrapping_mul(K_MUL1);
        offset += 16;
    }
    let tail0 = read_u64_le(bytes, len - 16);
    let tail1 = read_u64_le(bytes, len - 8);
    mix64(acc ^ tail0 ^ tail1.rotate_left(23))
}

/// Deterministic avalanching `core::hash::Hasher` implementation.
#[derive(Clone, Copy, Default)]
pub struct StriaHash {
    state: u64,
}

impl StriaHash {
    /// Computes the 64-bit hash of any `Hash` key.
    #[inline(always)]
    pub fn hash_one<K: Hash + ?Sized>(key: &K) -> u64 {
        let mut h = Self { state: K_SEED };
        key.hash(&mut h);
        h.finish()
    }
}

impl Hasher for StriaHash {
    #[inline(always)]
    fn finish(&self) -> u64 {
        mix64(self.state)
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        self.state = hash_u64_pair(self.state, hash_bytes(bytes));
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.state = self.state.rotate_left(17) ^ (i as u64).wrapping_mul(K_MUL0);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.state = self.state.rotate_left(23) ^ i.wrapping_mul(K_MUL0);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}
