# Benchmarking Protocol

`vectab` is measured through Foundry's paired-block benchmark harness (`bench/catalog.toml`, `bench/cpp/worker.cpp`, `bench/plans/`). Raw JSON outputs stay outside Git.

## Honest Physical Units

Every operation in `bench/catalog.toml` reports first-principles physical units (never synthetic `ops/s`):

- **`unit = "items"`, `primary_display = "latency"`** -> reported in **`ns/item`** (lower is better).
- **`peak_extra_bytes`** -> exact heap memory held by the container (`memory_usage_bytes()` or tracked allocation bytes for peers), enabling direct memory-efficiency comparison alongside speed.
- **Anti-cheat verification**: Every kernel computes a deterministic 64-bit verification digest over every returned result (found value, hit count, final table size, or iteration sum) and verifies it against an exact oracle on every batch.

## Authoritative Peer Anchors

All third-party peers are fetched portably at pinned revisions via CMake `FetchContent` when `BUILD_BENCHMARKS=ON`:

| Column ID | Library | Category |
|---|---|---|
| `vectab` | `vectab::flat_map` | Direct-SIMD / Tag-SIMD Cache-Line Groups + Self-Healing `OverflowFilter` |
| `unordered-dense` | `ankerl::unordered_dense::map` (`v4.5.0`) | SOTA Robin-Hood dense flat map |
| `phmap` | `phmap::flat_hash_map` (`v2.0.0`) | Header-only SwissTable |
| `emhash8` | `emhash8::HashMap` (pinned commit) | SOTA open-addressing flat map |
| `std-unordered` | `std::unordered_map` | C++20 standard library node-based baseline |

## Orthogonal Benchmark Regimes

1. **`lookup_hit`**: `u64` in-L2 (8K) & out-of-L3/DRAM (1M), `string_view` heterogeneous lookup (64K), and Zipfian hot-key skew (64K). Measures scalar `find()` honestly for every peer.
2. **`lookup_miss`**: 100% miss probing on `u64` (8K & 1M) and `string_view` (64K).
3. **`insert_grow`**: Full rehash cascade without `reserve()` on `u64` (256K) and `string` (64K).
4. **`erase_churn`**: Long-horizon steady-state 50% insert / 50% erase churn (10× table capacity of churn operations followed by miss probing), exposing tombstone rot and sticky-overflow saturation.
5. **`adversarial_keys`**: Stride-aligned low-zero-bit keys (`k << 16`) verifying hash avalanche robustness.
6. **`iterate_full`**: Full sequential scan over 256K entries.
7. **`batch_lookup`**: Out-of-L3 (1M) batched lookup comparing `vectab::find_batch` prefetch pipelining against scalar peer lookup loops.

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
