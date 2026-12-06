<h1 align="center">vectab</h1>

<p align="center">
  <strong>Cache-line SIMD hash tables with self-healing counting overflow filters.</strong><br>
  One C++20 + Google Highway engine for <code>flat_map</code> and <code>flat_set</code>: direct-SIMD integer lanes, zero tombstones, zero sticky-overflow rot, and pipelined DRAM batch lookup.
</p>

## Why vectab

Conventional open-addressing hash tables hit two structural ceilings:

1. **Two-stage `ctrl -> mask -> key` indirection**: SwissTable (`absl` / `phmap`) probes a separate 1-byte `h2` control array, extracts a match bitmask, then chases a second cache line to verify the actual key (suffering 1/128 false positives). Dense Robin-Hood tables (`unordered_dense`) similarly chase `buckets[i] -> values[idx]` across two serial DRAM fetches.
2. **Tombstone and sticky-overflow rot under churn**: SwissTable tombstones accumulate under steady-state insert/erase churn until a forced rehash. Sticky 1-bit overflow masks (`boost::unordered_flat_map`) permanently saturate to `0xFF` under long-horizon churn, losing single-group miss termination.

`vectab` addresses both with one deep, unified core engine:

- **Direct-SIMD Cache-Line Key Lanes**: For 32-bit and 64-bit integer/pointer keys with standard equality, `DirectSimdGroup` packs 8 bytes of metadata alongside 7 `u64` (or 14 `u32`) keys into one 64-byte cache line. Google Highway compares keys directly with zero sentinel values, zero `h2` false positives, and zero `ctrl -> key` indirection. For `u64 -> u64`, keys, metadata, and values fit inside one 128-byte group.
- **Co-located Tag-SIMD Groups**: For `std::string`, aggregates, floats, or custom comparators, `TagSimdGroup` plugs into the exact same `TableCore` using a 16-byte Highway tag header co-located with 12 slots.
- **Self-Healing Counting `OverflowFilter`**: Every group carries 8 independent 4-bit saturating-safe overflow counters (32 bits total). Erasing a key clears its slot immediately (**zero tombstones**) and decrements predecessor counters (**zero sticky-overflow rot**), while pruning 75%–87.5% of miss probes at the home group even at 87.5%–90% load factor.
- **Independent Double-Hashed Triangular Probing**: Each key probes `g_t = (g_{t-1} + t * odd_step(h)) & mask`, a proven bijection over `2^p` groups that eliminates primary and secondary clustering.
- **Pipelined Batch Lookup (`find_batch` / `contains_batch`)**: Overlaps L3/DRAM fetches via a bounded prefetch window for out-of-cache workloads.
- **Portable Google Highway SIMD**: Unconditionally backed by Google Highway (`>= 1.2.0`) across ARM64 NEON, ARM64 SVE, and x86_64 SSE2/AVX2/AVX-512, cleanly isolated in `cpp/src/` so public headers stay stdlib-only.
- **Modern C++20 ergonomics**: Transparent heterogeneous lookup (`std::string_view`), automatic `is_avalanching` defense against weak hashers, move-only and non-default-constructible values, and strong exception safety.

## Quick start

```cpp
#include <cstdint>
#include <string>
#include <string_view>

#include <vectab/vectab.hpp>

vectab::flat_map<std::uint64_t, std::uint64_t> ids;
ids.emplace(1001ULL, 42ULL);
if (auto it = ids.find(1001ULL); it != ids.end()) {
    it->second += 1;
}

vectab::flat_map<std::string, int> names;
names.emplace("ada", 1);
bool found = names.contains(std::string_view{"ada"});  // zero allocation
```

| API | Purpose |
|---|---|
| `vectab::flat_map<K, V, Hash, KeyEqual>` | Flat hash map backed by `TableCore` |
| `vectab::flat_set<K, Hash, KeyEqual>` | Flat hash set sharing `TableCore` with zero value storage |
| `find` / `contains` / `at` / `erase` | Single-key lookup and self-healing erase (supports transparent `Q`) |
| `find_batch` / `contains_batch` | Prefetch-pipelined batch lookup for L3/DRAM-resident tables |
| `vectab::Hash<T>` / `vectab::mix64` | High-entropy avalanching default hasher (transparent for strings) |

See the [getting started guide](docs/guide/getting-started.md) for CMake integration, custom hashers, and batch lookup examples.

## When to use something else

- **Pointer/reference stability across rehashes**: `vectab` is a flat open-addressing table; rehashes move elements. Use a node-based map if references must outlive growth.
- **Strict `std::pair<const K, V>&` iterator reference requirement**: `flat_map` uses Structure-of-Arrays key/value blocks for direct-SIMD integer keys and returns a lightweight `{ const K& first; V& second; }` reference proxy.
- **C++17 or older**: `vectab` requires C++20.

## Status by language

| Capability | C++20 (`cpp/`) | Rust (`rust/`) |
|---|---|---|
| `flat_map` & `flat_set` over shared `TableCore` | Implemented | Planned |
| `DirectSimdGroup` (`u32`/`i32`/`u64`/`i64`/ptr) & `TagSimdGroup` | Implemented | Planned |
| Self-healing 8 × 4-bit `OverflowFilter` | Implemented | Planned |
| Transparent lookup & `is_avalanching` mixer | Implemented | Planned |
| Prefetch-pipelined `find_batch` / `contains_batch` | Implemented | Planned |

## Learn more

| Topic | Document |
|---|---|
| Semantics, invalidation, exception safety, and memory bounds | [`conformance/semantics.md`](conformance/semantics.md) |
| Architecture, layout comparison, and `OverflowFilter` proof | [`docs/design/engine.md`](docs/design/engine.md) |
| Getting started and usage guide | [`docs/guide/getting-started.md`](docs/guide/getting-started.md) |
| Benchmarking protocol and peer anchors | [`docs/development/benchmarking.md`](docs/development/benchmarking.md) |
| Documentation ownership index | [`docs/README.md`](docs/README.md) |

## Contributing

Contributions are welcome; please read [`CONTRIBUTING.md`](CONTRIBUTING.md) first. Commits must carry a [Developer Certificate of Origin](https://developercertificate.org/) sign-off (`git commit -s`).

## License

`vectab` is licensed under the [BSD 2-Clause License](LICENSE).
