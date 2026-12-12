// SPDX-License-Identifier: BSD-2-Clause

//! Avalanching 64-bit folded-multiply (`mum_mix`) hash primitives matching C++ `stria`.

use core::hash::{Hash, Hasher};

const SECRET_0: u64 = 0xa076_1d64_78bd_642f;
const SECRET_1: u64 = 0xe703_7ed1_a0b4_28db;
const SECRET_2: u64 = 0x8ebc_6af0_9c88_c6e3;
const SECRET_3: u64 = 0x5899_65cc_7537_4cc3;
const K_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline(always)]
const fn mum_mix(a: u64, b: u64) -> u64 {
    let p = (a as u128).wrapping_mul(b as u128);
    (p as u64) ^ ((p >> 64) as u64)
}

/// Folded 128-bit multiply avalanching mixer (4 instructions, single constant on 64-bit ISAs).
#[inline(always)]
pub const fn mix64(x: u64) -> u64 {
    mum_mix(x.wrapping_add(K_SEED), K_SEED)
}

/// Hashes two 64-bit words in a single folded 128-bit multiply using `K_SEED`.
#[inline(always)]
pub const fn hash_u64_pair(lo: u64, hi: u64) -> u64 {
    mum_mix(lo.wrapping_add(K_SEED), hi ^ K_SEED)
}

/// Hashes two 32-bit words in a single folded 128-bit multiply.
#[inline(always)]
pub const fn hash_u32x2(a: u32, b: u32) -> u64 {
    mix64(((a as u64) << 32) | (b as u64))
}

/// Hashes three 32-bit words in a single folded 128-bit multiply.
#[inline(always)]
pub const fn hash_u32x3(a: u32, b: u32, c: u32) -> u64 {
    hash_u64_pair(((a as u64) << 32) | (b as u64), c as u64)
}

/// Streams two `u32` slices (`a` followed by `b`) through unrolled 2-at-a-time 64-bit folded
/// multiplies without copying or per-element `Chain` state machines.
#[inline]
pub fn hash_u32_pair_slices(seed: u64, a: &[u32], b: &[u32]) -> u64 {
    let n = a.len() + b.len();
    let mut h = seed ^ ((n as u64) << 32);
    if n == 0 {
        return mix64(h);
    }
    let mut it_a = a.chunks_exact(2);
    for p in &mut it_a {
        h = mum_mix(
            h ^ SECRET_0,
            (((p[0] as u64) << 32) | (p[1] as u64)) ^ SECRET_1,
        );
    }
    let b_rest = if let &[rem_a] = it_a.remainder() {
        if let Some((&first_b, tail_b)) = b.split_first() {
            h = mum_mix(
                h ^ SECRET_0,
                (((rem_a as u64) << 32) | (first_b as u64)) ^ SECRET_1,
            );
            tail_b
        } else {
            return mum_mix(h ^ SECRET_0, (rem_a as u64) ^ SECRET_2);
        }
    } else {
        b
    };
    let mut it_b = b_rest.chunks_exact(2);
    for p in &mut it_b {
        h = mum_mix(
            h ^ SECRET_0,
            (((p[0] as u64) << 32) | (p[1] as u64)) ^ SECRET_1,
        );
    }
    if let &[rem_b] = it_b.remainder() {
        mum_mix(h ^ SECRET_0, (rem_b as u64) ^ SECRET_2)
    } else {
        h
    }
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

#[cold]
#[inline(never)]
fn hash_bytes_long(bytes: &[u8], mut seed: u64) -> u64 {
    let len = bytes.len();
    let mut p = 0usize;
    let mut rem = len;
    let (mut s1, mut s2) = (seed, seed);
    while rem > 48 {
        seed = mum_mix(
            read_u64_le(bytes, p) ^ SECRET_1,
            read_u64_le(bytes, p + 8) ^ seed,
        );
        s1 = mum_mix(
            read_u64_le(bytes, p + 16) ^ SECRET_2,
            read_u64_le(bytes, p + 24) ^ s1,
        );
        s2 = mum_mix(
            read_u64_le(bytes, p + 32) ^ SECRET_3,
            read_u64_le(bytes, p + 40) ^ s2,
        );
        p += 48;
        rem -= 48;
    }
    seed ^= s1 ^ s2;
    while rem > 16 {
        seed = mum_mix(
            read_u64_le(bytes, p) ^ SECRET_1,
            read_u64_le(bytes, p + 8) ^ seed,
        );
        p += 16;
        rem -= 16;
    }
    let a = read_u64_le(bytes, len - 16);
    let b = read_u64_le(bytes, len - 8);
    mum_mix(SECRET_1 ^ (len as u64), mum_mix(a ^ SECRET_1, b ^ seed))
}

/// High-throughput wyhash-class byte-slice hasher matching C++ `stria::hash_bytes`.
#[inline]
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let mut seed = SECRET_0 ^ mum_mix(SECRET_0, SECRET_1);
    let (mut a, mut b) = (0u64, 0u64);
    if len <= 16 {
        if len >= 4 {
            let mid = (len >> 3) << 2;
            a = (read_u32_le(bytes, 0) << 32) | read_u32_le(bytes, mid);
            b = (read_u32_le(bytes, len - 4) << 32) | read_u32_le(bytes, len - 4 - mid);
        } else if len > 0 {
            a = ((bytes[0] as u64) << 16)
                | ((bytes[len >> 1] as u64) << 8)
                | (bytes[len - 1] as u64);
        }
    } else if len <= 32 {
        seed = mum_mix(
            read_u64_le(bytes, 0) ^ SECRET_1,
            read_u64_le(bytes, 8) ^ seed,
        );
        a = read_u64_le(bytes, len - 16);
        b = read_u64_le(bytes, len - 8);
    } else if len <= 48 {
        seed = mum_mix(
            read_u64_le(bytes, 0) ^ SECRET_1,
            read_u64_le(bytes, 8) ^ seed,
        );
        seed = mum_mix(
            read_u64_le(bytes, 16) ^ SECRET_1,
            read_u64_le(bytes, 24) ^ seed,
        );
        a = read_u64_le(bytes, len - 16);
        b = read_u64_le(bytes, len - 8);
    } else {
        return hash_bytes_long(bytes, seed);
    }
    mum_mix(SECRET_1 ^ (len as u64), mum_mix(a ^ SECRET_1, b ^ seed))
}

/// Deterministic single-multiply-per-word `core::hash::Hasher` implementation.
#[derive(Clone, Copy)]
pub struct StriaHash {
    state: u64,
}

impl Default for StriaHash {
    #[inline(always)]
    fn default() -> Self {
        Self { state: SECRET_0 }
    }
}

impl StriaHash {
    /// Computes the 64-bit hash of any `Hash` key.
    #[inline(always)]
    pub fn hash_one<K: Hash + ?Sized>(key: &K) -> u64 {
        let mut h = Self { state: SECRET_0 };
        key.hash(&mut h);
        h.state
    }
}

impl Hasher for StriaHash {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        self.state = mum_mix(self.state ^ hash_bytes(bytes), SECRET_2);
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.write_u64(i as u64);
    }

    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        self.write_u64(i as u64);
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.state = mum_mix(self.state ^ i, SECRET_1);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}
