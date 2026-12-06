# Benchmarking Protocol

`stria` is measured through Foundry's paired-block benchmark harness (`bench/catalog.toml`, `bench/cpp/worker.cpp`, `bench/plans/`). Raw JSON outputs stay outside Git.

## Honest Physical Units

Every operation in `bench/catalog.toml` reports first-principles physical units (never synthetic `ops/s`):

- **`unit = "items"`, `primary_display = "latency"`** -> reported in **`ns/item`** (lower is better).
- **`peak_extra_bytes`** -> exact heap memory held by the container (`memory_usage_bytes()` or tracked allocation bytes for peers), enabling direct memory-efficiency comparison alongside speed.
- **Anti-cheat verification**: Every kernel computes a deterministic 64-bit verification digest over every returned result (and verifies exact Python 3.7+ insertion order on ordered benchmarks) against an exact oracle on every batch.

## Authoritative Peer Anchors

All third-party peers are fetched portably at pinned revisions via CMake `FetchContent` when `BUILD_BENCHMARKS=ON`:

| Column ID | Library | Category |
|---|---|---|
| `stria` | `stria::flat_map` / `stria::ordered_map` | Direct-SIMD / Tag-SIMD / IndexedTagGroup + Self-Healing `OverflowFilter` |
| `stria-arena` | `stria::ordered_map` (bump arena) | `ordered_map` backed by `is_noop_deallocate = true` bump arena |
| `cpython-dict` | CPython 3.7+ compact dict reference | `DKIX_EMPTY` / `DKIX_DUMMY` tombstones + perturbation probing + dense `dk_entries` |
| `unordered-dense` | `ankerl::unordered_dense::map` (`v4.5.0`) | SOTA Robin-Hood dense flat map |
| `phmap` | `phmap::flat_hash_map` (`v2.0.0`) | Header-only SwissTable |
| `emhash8` | `emhash8::HashMap` (pinned commit) | SOTA open-addressing flat map |
| `std-unordered` | `std::unordered_map` | C++20 standard library node-based baseline |

## Orthogonal Benchmark Regimes

1. **`lookup_hit`**: `u64` in-L2 (8K), high-load 87.2% (800K), genuinely DRAM-exceeding (4M / 256K queries), `string_view` heterogeneous lookup (64K), and Zipfian hot-key skew (64K).
2. **`lookup_miss`**: 100% miss probing on `u64` (8K, 800K high-load 87.2%, 4M DRAM) and `string_view` (64K).
3. **`insert_grow`**: Full rehash cascade without `reserve()` on `u64` (256K) and `string` (64K).
4. **`erase_churn`**: Long-horizon steady-state 50% insert / 50% erase churn (10× table capacity of churn operations followed by miss probing), exposing tombstone rot and sticky-overflow saturation.
5. **`adversarial_keys`**: Stride-aligned low-zero-bit keys (`k << 16`) verifying hash avalanche robustness.
6. **`iterate_full`**: Full sequential scan over 256K entries (`for_each` on `stria::flat_map`).
7. **`batch_lookup`**: Out-of-L3 DRAM (4M entries, 256K distinct mixed queries) comparing single-pass `stria::flat_map::find_batch_each` L1D prefetch pipelining against scalar peer lookups.
8. **`ordered_small`**: 12-key local dict lifecycle (build + lookup + overwrite + exact-order iterate) comparing `stria::ordered_map` (heap & bump arena) against CPython compact dict reference and `std::unordered_map`.
9. **`ordered_jit_ic`**: 64-key JIT inline-cache lookup (`version_tag()` + `value_at_index(idx)`) vs full hash lookup.
10. **`ordered_churn`**: 10× steady-state 50/50 insert/erase churn verifying exact Python 3.7+ insertion order + post-churn miss latency against CPython compact dict (`DKIX_DUMMY` tombstones).
11. **`ordered_iterate`**: Dense insertion-ordered iteration (256K) comparing `stria::ordered_map` against `unordered_dense`, `phmap`, CPython compact dict, and `std::unordered_map`.

## Commands

Run from the repository root:

```sh
# Governance, SPDX, AST boundaries, and symlink checks
bun run --silent tools check

# Core Engine Production SLOC accounting
bun run --silent tools code HEAD --text

# Paired peer comparison across all benchmarks (fast local run)
bun run --silent tools compare peers --blocks 3

# Paired commit-vs-HEAD regression check during optimization
bun run --silent tools compare commit HEAD
```
