<h1 align="center">stria</h1>

<p align="center">
  <strong>Single-cache-line SIMD hash tables and JIT-ready insertion-ordered maps in C++20 + Google Highway.</strong><br>
  One shared probing engine powering <code>flat_map</code>, <code>flat_set</code>, and Python 3.7+ <code>ordered_map</code>: parallel SIMD key lanes, 64B cache-line strata, self-healing counting overflow filters, and zero-cost arena destruction.
</p>

## Why `stria`

**`stria`** (*Latin: parallel architectural groove or fluted lane*, pairing with `tessera-order`) captures the three pillars of the engine:

1. **Parallel SIMD key lanes (`DirectSimdGroup`)**: For 32-bit and 64-bit integers and pointers with standard equality, 7 `u64` (or 14 `u32`) keys sit at bytes `0..55` alongside 8 bytes of metadata at bytes `56..63` (permanently `0` occupancy bits, zero `KEY_LANE_OFFSET`, zero sentinel values, zero `h2` false positives). On ARM64 NEON, Google Highway packs match results into canonical 4-bit/lane `SimdMask` nibbles via a single narrowing shift (`shrn.8b`) with zero constant-pool loads and zero horizontal `addv`/`addp` reductions; on x86_64 and scalable SVE, `SimdMask` adapts transparently to 1-bit/lane masks.
2. **Cache-line strata (`IndexedTagGroup` + dense `EntryLog` for `stria::ordered_map`)**: A JIT-ready Python 3.7+ insertion-ordered map sharing ~90% of the core engine (`ProbeSeq`, `GroupProber`, `SimdMask`, `OverflowFilter`, `Hash`, `ByteAllocator`). Small dicts (`<= 12` entries) allocate zero index groups and probe an inline 16B SIMD `TagHeader`; larger dicts promote smoothly to 64B power-of-2 `IndexedTagGroup` strata (`lsl #6` addressing) backed by a dense `EntryLog` with stable JIT offsets (`version_tag_` at byte `0`, `entries_` at byte `8`).
3. **Self-healing counting `OverflowFilter`**: Every group carries 8 independent 4-bit saturating-safe overflow counters (32 bits total). Erasing a key clears its slot immediately (**zero tombstones**) and decrements predecessor counters (**zero sticky-overflow rot**), pruning 75%–87.5% of miss probes at the home group even at 87.2%–90% load factor.

Additional highlights:
- **Single-pass pipelined DRAM batch lookup (`find_batch_each` / `find_batch` / `contains_batch`)**: Consumes `(index, key, value)` immediately while each 64B/128B group is hot in L1D (`prfm pldl1keep`), with a slim 8B `const Group*` prefetch ring for `DirectSimdGroup`.
- **Pluggable `ByteAllocator` & zero-cost arena teardown**: Supports custom bump/lexical arenas (such as `dct8::lexical_arena`) via `is_noop_deallocate = true`, turning trivial `(K, V)` destructors into zero-instruction no-ops.
- **Portable Google Highway SIMD**: Unconditionally backed by Google Highway (`>= 1.2.0`) across ARM64 NEON, ARM64 SVE, and x86_64 SSE2/AVX2/AVX-512, cleanly isolated in `cpp/src/` so public headers stay strictly stdlib-only.
- **Modern C++20 ergonomics**: Transparent heterogeneous lookup (`std::string_view`), automatic `is_avalanching` defense against weak hashers, `for_each(fn)` zero-overhead traversal, move-only and non-default-constructible values, and strong exception safety.

## Quick start

```cpp
#include <cstdint>
#include <string>
#include <string_view>

#include <stria/stria.hpp>

// 1. Direct-SIMD flat_map (u64 -> u64 fits in one 128B group)
stria::flat_map<std::uint64_t, std::uint64_t> ids;
ids.emplace(1001ULL, 42ULL);
if (auto it = ids.find(1001ULL); it != ids.end()) {
    it->second += 1;
}

// 2. Transparent zero-allocation string lookup
stria::flat_map<std::string, int> names;
names.emplace("ada", 1);
bool found = names.contains(std::string_view{"ada"});

// 3. JIT-ready Python 3.7+ insertion-ordered map
stria::ordered_map<std::string, std::uint64_t> locals;
locals.emplace("x", 10ULL);
locals.emplace("y", 20ULL);
const std::uint64_t ver = locals.version_tag();
const std::int32_t idx = locals.find_index(std::string_view{"x"});
locals.insert_or_assign("x", 99ULL);  // preserves order AND keeps version_tag() == ver
```

| API | Purpose |
|---|---|
| `stria::flat_map<K, V, Hash, KeyEqual, Alloc>` | Flat hash map backed by `TableCore` (`DirectSimdGroup` / `TagSimdGroup`) |
| `stria::flat_set<K, Hash, KeyEqual, Alloc>` | Flat hash set sharing `TableCore` with zero value storage |
| `stria::ordered_map<K, V, Hash, KeyEqual, Alloc>` | JIT-ready Python 3.7+ insertion-ordered map (`small-dict` + `IndexedTagGroup` + `EntryLog`) |
| `find_batch_each` / `find_batch` / `contains_batch` | Single-pass L1D prefetch-pipelined batch lookup for DRAM-resident tables |
| `for_each(fn)` | Zero-iterator-overhead traversal over live entries |
| `stria::ByteAllocator` / `stria::AlignedHeapAllocator` | Aligned byte allocator concept supporting bump/lexical arenas |
| `stria::Hash<T>` / `stria::mix64` / `stria::hash_bytes` | Avalanching default hasher (transparent for strings, unrolled `<= 48B`) |

See the [getting started guide](docs/guide/getting-started.md) for CMake integration, custom hashers, `BumpArenaAllocator` examples, and batch lookup usage.

## When to use something else

- **Pointer/reference stability across rehashes**: `stria` is a flat/compact open-addressing library; rehashes and compaction move elements. Use a node-based map if references must outlive growth.
- **Strict `std::pair<const K, V>&` iterator reference requirement**: `flat_map` and `ordered_map` return lightweight `{ const K& first; V& second; }` reference proxies supporting structured bindings (`for (auto [k, v] : map)`) and `it->first` / `it->second`.
- **C++17 or older**: `stria` requires C++20.

## Status by language

| Capability | C++20 (`cpp/`) | Rust (`rust/`) |
|---|---|---|
| `flat_map` & `flat_set` over shared `TableCore` + `ProbeSeq`/`GroupProber` | Implemented | Planned |
| `DirectSimdGroup` (metadata in lane 7 / 14–15) & `TagSimdGroup` | Implemented | Planned |
| Target-adaptive `SimdMask<Bits, Shift>` (NEON 4-bit `shrn.8b` / x86 & SVE 1-bit) | Implemented | Planned |
| Self-healing 8 × 4-bit `OverflowFilter` | Implemented | Planned |
| JIT-ready Python 3.7+ `ordered_map` (`small-dict`, `version_tag`, `EntryLog`, compaction) | Implemented | Planned |
| Single-pass `find_batch_each` / `find_batch` / `contains_batch` & `ByteAllocator` | Implemented | Planned |

## Learn more

| Topic | Document |
|---|---|
| Semantics, insertion order, JIT contract, invalidation, and exception safety | [`conformance/semantics.md`](conformance/semantics.md) |
| Architecture, disassembly-driven SIMD, `ordered_map` strata, and `OverflowFilter` | [`docs/design/engine.md`](docs/design/engine.md) |
| Getting started, `ordered_map`, and `BumpArenaAllocator` guide | [`docs/guide/getting-started.md`](docs/guide/getting-started.md) |
| Benchmarking protocol and peer anchors | [`docs/development/benchmarking.md`](docs/development/benchmarking.md) |
| Documentation ownership index | [`docs/README.md`](docs/README.md) |

## Contributing

Contributions are welcome; please read [`CONTRIBUTING.md`](CONTRIBUTING.md) first. Commits must carry a [Developer Certificate of Origin](https://developercertificate.org/) sign-off (`git commit -s`).

## License

`stria` is licensed under the [BSD 2-Clause License](LICENSE).
