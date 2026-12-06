# Engine Design

This document records the structural choices, rejected alternatives, disassembly-driven SIMD layout, and hardware physics behind `stria`'s shared core engine (`ProbeSeq`, `GroupProber`, `SimdMask`, `TableCore`, `OrderedTableCore`, `OverflowFilter`, and Google Highway SIMD kernels).

## Problem Statement

Modern open-addressing hash tables hit three concrete hardware and algorithmic walls:

1. **The two-stage `ctrl -> mask -> key` indirection wall**: SwissTable (`absl::flat_hash_map`, `phmap::flat_hash_map`) stores 1-byte `h2` control tags in a separate array from `std::pair<K, V>` slots. Every lookup executes a serial dependent chain: load `ctrl` cache line -> SIMD match `h2` -> extract bitmask -> load a *second* cache line for `slot[i].key` -> verify equality (suffering 1/128 false positives). Robin-Hood dense tables (`ankerl::unordered_dense`) similarly chase `bucket[i].value_idx -> values[idx]` across two serial DRAM fetches on large tables.
2. **Tombstone rot and sticky-overflow rot under sustained churn**:
   - SwissTable (`0xFE`) and CPython compact dicts (`DKIX_DUMMY = -2`) rely on tombstones that degrade miss latency under steady-state 50/50 churn until a forced rebuild.
   - `boost::unordered_flat_map` eliminates tombstones with a 1-byte sticky overflow bitmask that permanently latches to `0xFF` under unbounded churn.
3. **ARM64 NEON movemask overhead & serial DRAM stalls**:
   - Emulating x86 `pmovmskb` on ARM64 NEON via `StoreMaskBits` loads a 16-byte bit-weight constant pool and runs horizontal `addp`/`addv` reductions on every lookup.
   - Scalar `find()` stalls for full L3/DRAM latency (~60–100 ns) when tables exceed L3 cache.

## Design Alternatives Considered

Per *A Philosophy of Software Design*, we compared complete structural representations on lookup, churn, ordered iteration, and memory workloads:

| Architecture | Cache lines on `u64` DRAM `find` | `h2` false positives on `u64` | Erase mechanism | Long-horizon 50/50 churn behavior | Conceptual complexity |
|---|---|---|---|---|---|
| **Alt 1: 16-slot SwissTable** (`ctrl[]` + `slots[]` + tombstones) | 2 (separate `ctrl` & `slots`) | 1/128 per probe | Tombstone `0xFE` + `growth_left` | Tombstones accumulate; miss probes lengthen until forced rehash | Moderate |
| **Alt 2: 15-slot Co-located Sticky-Overflow Group** (`ctrl[15]` + 1B sticky) | 1–2 (`ctrl -> key` dependent) | 1/128 per probe | Clear slot; overflow stays sticky | **Sticky-overflow rot**: 8 bits latch to `0xFF` permanently | Moderate |
| **Chosen: Unified `stria` Probe Engine** (`DirectSimdGroup` / `TagSimdGroup` / `IndexedTagGroup` + 32-bit `OverflowFilter` + `ProbeSeq`) | **1** (64B `KeyBlock`, 128B full `u64->u64` group = 1 M4 cache line) | **0** on `DirectSimdGroup`; 1/128 on tag groups | Clear slot + exact decrement on `OverflowFilter` | **Self-healing**: zero tombstones and overflow counters return to `0` | **Low & deep**: shared `ProbeSeq` + `GroupProber` + `SimdMask` across both `flat_map` and `ordered_map` |

## Disassembly-Driven Architecture

### 1. Target-Adaptive `SimdMask<Bits, Shift>` & Google Highway Isolation

Public headers under `cpp/include/` are strictly stdlib-only and forbidden from including `<hwy/...>` (enforced by `policy.toml`'s `public-header-isolation` boundary). All SIMD matching lives in [`cpp/src/simd_kernels.cpp`](../../cpp/src/simd_kernels.cpp), backed unconditionally by Google Highway (`>= 1.2.0`):

- **ARM64 NEON (`Shift = 2`, 4 bits/lane)**: `match_tag16` / `match_empty16` / `match_occupied16` pack 16 comparison bytes into 16 canonical 4-bit nibbles via `hn::ShiftRight<4>` + `hn::TruncateTo` (compiling to a single `shrn.8b` + `fmov` + `and #0x1111111111111111` — **6 instructions total**, zero `addv.8h`, zero `addp`, zero constant-pool loads). `match_u64x8` packs four `2×64`-bit comparisons via `uzp1.4s` -> `uzp1.8h` -> `xtn.8b` -> `shrn.8b` -> `fmov` -> `and #0x11111111`.
- **x86_64 SSE2/AVX2/AVX-512 & ARM64 SVE (`Shift = 0`, 1 bit/lane)**: Uses native `hn::StoreMaskBits` (`pmovmskb` / predicate mask extraction).
- Because every matching lane occupies a single canonical bit at `lane << Shift`, `SimdMask::pop_first()` (`bits &= bits - 1`), `first()` (`countr_zero(bits) >> Shift`), `count()` (`popcount(bits)`), and `higher_than(slot)` work identically across all ISAs.

### 2. Tail-Metadata `DirectSimdGroup` (Zero `KEY_LANE_OFFSET`)

- `DirectSimdGroup<u64>` places `Key keys[7]` at offsets `0..55` (lanes `0..6`), canonical `uint32_t occupied_mask` at offsets `56..59`, and `OverflowFilter` at offsets `60..63` (lane 7 permanently unoccupied).
- `DirectSimdGroup<u32>` places `Key keys[14]` at offsets `0..55` (lanes `0..13`), `uint16_t occupied_bits` at offsets `56..57`, and `OverflowFilter` at offsets `60..63`.
- Deleting `KEY_LANE_OFFSET` unifies `DirectSimdGroup` and `TagSimdGroup` behind one `match_key()` contract where SIMD lane index == slot index.
- Group allocation (`GroupAllocation`) initializes only the 8B/16B metadata header, eliminating double-zeroing of uninitialized `keys[]`/`slots[]` payload arrays.

### 3. Shared Probe Engine (`ProbeSeq` + `GroupProber` + `ByteAllocator`)

- [`cpp/include/stria/detail/probe_engine.hpp`](../../cpp/include/stria/detail/probe_engine.hpp) is the single authority for double-hashed triangular probing (`g_t = (g_{t-1} + t * ((h >> 12) | 1)) & mask`), `OverflowFilter` healing, group sizing, L1D prefetch (`__builtin_prefetch(ptr, 0, 3)` -> `prfm pldl1keep`), and `ByteAllocator`.
- Single-pass `find_batch_each(keys, on_hit, on_miss)` overlaps 16 L1D prefetches and invokes `on_hit` while each group is hot in L1D; for `DirectSimdGroup`, the prefetch ring stores only 8B `const Group*` pointers and recomputes `mix_hash` only on the rare miss branch where `has_any_overflow()` is true.

### 4. JIT-Ready `stria::ordered_map` (`OrderedTableCore`)

```mermaid
flowchart LR
  subgraph Obj["ordered_map JitState (standard-layout)"]
    VT["offset 0: uint64_t version_tag_"]
    EP["offset 8: EntrySlot* entries_"]
    GP["offset 16: IndexedTagGroup* groups_"]
    SH["offset 64: 16B inline small_hdr_ (shift_ == 0)"]
  end

  subgraph Index["64B IndexedTagGroup Strata (lsl #6)"]
    TH["16B TagHeader: 12B ctrl + 4B OverflowFilter"]
    IX["48B: 12 x uint32_t entry_idx"]
  end

  subgraph Log["Dense EntryLog + live_bits"]
    E0["Entry[0]: {key, value}"]
    E1["Entry[1]: {key, value}"]
    EN["Entry[tail-1]: {key, value}"]
  end

  GP --> Index
  IX --> Log
  EP --> Log
```

- **Small-dict fast path (`shift_ == 0`, `entry_cap_ <= 12`)**: Zero `groups_` allocation; single 16B SIMD `match_tag16` on inline `small_hdr_` where slot `i == entry_idx i`.
- **Indexed mode (`shift_ != 0`)**: 64-byte power-of-2 `IndexedTagGroup` (`lsl #6` addressing) with zero tombstones and self-healing `OverflowFilter` via `GroupProber::erase_slot_and_heal()`.
- **Order-preserving compaction**: Erasing clears the index slot, destroys `entries_[idx]`, clears `live_bits_`, and rewinds trailing dead `tail_`. When `tail_ == entry_cap_` and `size_ * 2 <= entry_cap_`, live entries compact in-place preserving exact Python 3.7+ insertion order.
- **Zero-cost arena teardown**: When backed by a `ByteAllocator` with `is_noop_deallocate = true` and trivially destructible `(K, V)`, `~OrderedTableCore()` (and `~TableCore()`) compiles to zero instructions.

## Known Trade-Offs and Cumulative Debt

- **Proxy iterators**: `flat_map::iterator` and `ordered_map::iterator` yield `{ const K& first; V& second; }` reference proxies rather than `std::pair<const K, V>&`. Standard structured bindings (`auto [k, v]`) and `it->first` / `it->second` work transparently.
- **Per-group 4-bit counter saturation**: Under an adversarial all-collision attack placing >= 15 live keys into the exact same `(group, bucket)`, that single nibble pins at `15` until `rehash()`, compaction, or `clear()`. Correctness is preserved; only early-exit pruning on that specific nibble degrades until the next rehash/compaction.
