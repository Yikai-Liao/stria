# Engine Design

This document records the structural choices, rejected alternatives, and hardware physics behind `vectab`'s shared core engine (`TableCore`, `Group`, `OverflowFilter`, and Google Highway SIMD kernels).

## Problem Statement

Modern open-addressing hash tables hit three concrete hardware and algorithmic walls:

1. **The two-stage `ctrl -> mask -> key` indirection wall**: SwissTable (`absl::flat_hash_map`, `phmap::flat_hash_map`) stores 1-byte `h2` control tags in a separate array from `std::pair<K, V>` slots. Every lookup executes a serial dependent chain: load `ctrl` cache line -> SIMD match `h2` -> extract bitmask -> load a *second* cache line for `slot[i].key` -> verify equality (retrying on 1/128 false positives). Robin-Hood dense tables (`ankerl::unordered_dense`) similarly chase `bucket[i].value_idx -> values[idx]` across two serial DRAM fetches on large tables.
2. **Tombstone rot and sticky-overflow rot under sustained churn**:
   - SwissTable replaces erased entries in full groups with tombstones (`0xFE`). Miss probes cannot terminate at tombstones, so 50/50 insert/erase churn degrades miss latency and forces periodic rehash cycles.
   - `boost::unordered_flat_map` eliminates tombstones with a 1-byte overflow bitmask (8 sticky bits per 15-slot group). Because a 1-bit flag cannot be decremented on erase, long-horizon churn permanently latches every group's overflow byte to `0xFF`, destroying single-group miss termination until a rehash.
3. **Serial DRAM stall on out-of-cache lookups**: Scalar `find()` stalls for full L3/DRAM latency (~60–100 ns) on every key when the table exceeds L3 cache.

## Design Alternatives Considered

Per *A Philosophy of Software Design*, we compared three complete structural representations on the same lookup, churn, and memory workloads before implementing:

| Architecture | Cache lines on `u64` DRAM `find` | `h2` false positives on `u64` | Erase mechanism | Long-horizon 50/50 churn behavior | Conceptual complexity |
|---|---|---|---|---|---|
| **Alt 1: 16-slot SwissTable** (`ctrl[]` + `slots[]` + tombstones) | 2 (separate `ctrl` & `slots` lines) | 1/128 per probe | Tombstone `0xFE` + `growth_left` budget | Tombstones accumulate; miss probes lengthen until forced rehash | Moderate (tombstone reuse + rehash-in-place) |
| **Alt 2: 15-slot Co-located Boost-style Group** (`ctrl[15]` + 1B sticky overflow) | 1–2 (still `ctrl -> key` dependent) | 1/128 per probe | Clear slot; overflow bits stay sticky | **Sticky-overflow rot**: 8 overflow bits latch to `0xFF` permanently | Moderate (sticky bitmask + rehash recovery) |
| **Chosen: Unified Cache-Line Group Engine (`vectab`)** (`DirectSimdGroup` / `TagSimdGroup` + 32-bit `OverflowFilter` + double-hashed triangular probing) | **1** (64B `KeyBlock`, 128B full `u64->u64` group = 1 M4 cache line) | **0** on `DirectSimdGroup`; 1/128 on `TagSimdGroup` | Clear slot + exact decrement on `OverflowFilter` | **Self-healing**: zero tombstones and overflow counters return to `0` | **Low & deep**: one `TableCore` over one 6-method `Group` concept |

### Why the Chosen Design Wins

1. **Deep module, zero core duplication**: `TableCore` owns all probing, insertion, erase, rehash, iteration, and pipelined batch lookup logic. It never branches on key type; instead it delegates slot matching and storage to a narrow `GroupLayout` policy (`DirectSimdGroup` or `TagSimdGroup`) sharing one `OverflowFilter` primitive.
2. **Direct-SIMD breaks the `ctrl -> mask -> key` chain**: For fixed-width 32-bit and 64-bit integer/pointer keys with standard equality, `DirectSimdGroup` packs an 8-byte metadata word (`occupied_mask` + 32-bit `OverflowFilter`) alongside 7 `u64` keys (or 14 `u32` keys) into **one single 64-byte aligned `KeyBlock`**:
   - Lane 0 (or lanes 0..1 for 32-bit) holds `meta`, and the corresponding bits in `occupied_mask` are **permanently `0`**.
   - Google Highway compares all 8 `u64` (or 16 `u32`) lanes against the search key in one aligned 64-byte SIMD pass and masks with `& occupied_mask`.
   - Result: **zero sentinel keys**, **zero false positives**, **zero `ctrl -> key` indirection**, and for `u64 -> u64` (`64B KeyBlock + 64B Values = 128B`), the entire group fits in **one Apple Silicon 128B cache line** (or one x86_64 adjacent-line prefetch pair). For `flat_set<u64>`, the entire group is **64 bytes**.
3. **Co-located `TagSimdGroup` for arbitrary keys**: For `std::string`, structs, floats, or custom `KeyEqual`, `TagSimdGroup` packs 12 `ctrl` bytes (`0x00` empty, `0x80 | h2` occupied) + the **exact same 4-byte `OverflowFilter`** into one 16-byte SIMD header co-located with 12 `Slot` entries inside the same group struct.
4. **Self-Healing Counting `OverflowFilter` (8 × 4-bit buckets)**:
   - Replaces both SwissTable tombstones and Boost's sticky 1-bit bloom mask with 8 exact 4-bit saturating-safe counters (`0..14` exact, `15` saturated).
   - Misses check `((nibbles >> (bucket * 4)) & 0xF) == 0` in 2 ALU instructions. Even when a group has 1–2 overflowed keys at 87.5%–90% load factor, **75%–87.5% of misses still terminate at `g_0` in a single cache line**.
   - Erasing an overflowed key decrements its bucket counter on each predecessor group (`g_0 .. g_{d-1}`). Infinite 50/50 churn **self-heals** back to `0` instead of rotting.
5. **Independent Double-Hashed Triangular Probing**:
   - Every key probes `g_0 = primary(h)`, `g_t = (g_{t-1} + t * odd_step(h)) & group_mask`, where `odd_step(h) = (h >> 12) | 1`.
   - Because triangular numbers `t(t+1)/2` form a bijection modulo `2^p` and any odd `step` is coprime to `2^p`, the probe sequence is mathematically guaranteed to visit **every group exactly once** (zero duplicates, ensuring exact `OverflowFilter` accounting) while eliminating both primary and secondary clustering.
   - Disjoint hash bit slices keep every decision statistically independent: bits `0..6` -> `h2`, bits `7..9` -> `OverflowFilter` bucket, bits `12..43` -> odd `step`, top `p` bits -> `g_0`.

## Layout Diagram

```mermaid
flowchart LR
  H["64-bit Mixed Hash h"] --> G0["g_0: top p bits"]
  H --> ST["odd_step: bits 12..43"]
  H --> OB["OverflowFilter bucket: bits 7..9"]
  H --> H2["h2 tag: bits 0..6 (TagSimdGroup)"]

  subgraph Direct["DirectSimdGroup (u64 -> u64, 128B aligned)"]
    KB["64B KeyBlock: [8B meta (mask + 8x4b OverflowFilter) | 7 x u64 keys]"]
    VB["64B ValueBlock: [7 x u64 values]"]
  end

  subgraph Tag["TagSimdGroup (arbitrary K -> V)"]
    TH["16B Header: [12 x u8 ctrl | 4B 8x4b OverflowFilter]"]
    TS["12 x Slot (aligned K, V storage)"]
  end

  G0 --> Direct
  G0 --> Tag
```

## Google Highway SIMD Isolation

Public headers under `cpp/include/` are strictly stdlib-only and forbidden from including `<hwy/...>` (enforced mechanically by `policy.toml`'s `public-header-isolation` boundary).

All SIMD group matching lives in one file, [`cpp/src/simd_kernels.cpp`](../../cpp/src/simd_kernels.cpp), which depends unconditionally on Google Highway (`>= 1.2.0`):
- Uses `hn::CappedTag<T, Lanes>` + `hn::LoadU` (via byte load + `hn::BitCast` to avoid any strict-aliasing UB across integer/pointer types) + `hn::Eq` + universal `hn::StoreMaskBits` (compatible with Highway 1.2.0+ across ARM64 NEON, ARM64 SVE, and x86_64 SSE2/AVX2/AVX-512). On fixed 128-bit SIMD targets (`!HWY_HAVE_SCALABLE && HWY_MAX_BYTES == 16`), four 2×64-bit (or 4×32-bit) equality masks are packed via `hn::ConcatEven` into a single vector before one `hn::StoreMaskBits` transfer, eliminating multi-transfer SIMD-to-GPR stalls.
- Under Release builds with IPO (`VECTAB_ENABLE_IPO=ON`), link-time optimization inlines the Highway leaf kernels directly into `TableCore`'s hot loops with zero call overhead.

## Pipelined Batch Lookup

For L3/DRAM-resident tables, `find_batch` and `contains_batch` overlap independent memory fetches using a fixed-size circular prefetch window (`W = 16`):
1. Compute `h_i` and primary group address `&groups_[g_0(h_i)]` for keys `0..W-1` and issue read prefetches (`__builtin_prefetch(..., 0, 1)`).
2. As each key `i` exits the prefetch window, resolve its group match (typically hitting in L1 because its 64B/128B group arrived while earlier keys executed) while prefetching key `i + W`.

## Known Trade-Offs and Cumulative Debt

- **Proxy iterators on `flat_map`**: SoA key/value storage in `DirectSimdGroup` means `flat_map::iterator` yields a lightweight reference proxy (`{ const K& first; V& second; }`) rather than `std::pair<const K, V>&`. Standard structured bindings (`auto [k, v]`) and `it->first` / `it->second` work transparently, while code strictly requiring `&(*it)` to be `std::pair<const K, V>*` should use `std::unordered_map` or an AoS map.
- **Per-group 4-bit counter saturation**: Under an adversarial all-collision attack placing >= 15 live keys into the exact same `(group, bucket)`, that single nibble pins at `15` until `rehash()` or `clear()`. Correctness is preserved; only early-exit pruning on that specific nibble degrades until the next rehash.
