# vectab Semantics and Contracts

This document is the single source of truth for language-agnostic behavior, safety, invalidation, and memory guarantees across all `vectab` language implementations.

## Containers and Shared Core

`flat_map<K, V, Hash, KeyEqual>` and `flat_set<K, Hash, KeyEqual>` are thin public adapters over one shared open-addressing table engine (`TableCore`). `flat_set<K>` stores an empty zero-size mapped payload (`EmptyValue`) with zero wasted value storage per slot.

## Key, Value, and Entry Requirements

- **Keys (`K`)**: Must be destructible and move-constructible (or copy-constructible when copying the table or falling back on throwing move during rehash). No sentinel key value is ever reserved; every bit pattern of `K` (including `0`, `-1`, `UINT64_MAX`, empty strings, and `nullptr`) is a valid key.
- **Values (`V`)**: Move-only and non-default-constructible types (e.g., `std::unique_ptr<T>`) are fully supported. Unused table slots remain uninitialized storage; `V` is never default-constructed except by `flat_map::operator[]`.
- **Entry proxy references (`flat_map`)**: Because cache-line direct-SIMD layouts store keys and values in Structure-of-Arrays (SoA) blocks inside each group, `flat_map::iterator::operator*()` returns a lightweight reference proxy (`{ const K& first; V& second; }`, or `const V&` for `const_iterator`). Structured bindings (`for (auto [k, v] : map)`), `it->first`, `it->second`, and `&it->second` (`V*`) work identically across both `DirectSimdGroup` and `TagSimdGroup` layouts.
- **Direct references (`flat_set`)**: `flat_set::iterator::operator*()` returns `const K&` directly.

## Hashing, Equality, and Transparent Lookup

- **Avalanching contract (`is_avalanching`)**:
  - `vectab::Hash<T>` defines `using is_avalanching = void;` and provides full 64-bit avalanche dispersion for integral types, pointers, enums, and strings (`std::string`, `std::string_view`, `const char*`).
  - If a caller supplies a custom `Hash` type that does **not** declare `is_avalanching` (including `std::hash<uint64_t>`), the engine automatically applies a fast 64-bit folded-multiply avalanche mixer before computing group indices, tags, and probe strides. This guarantees resilience against stride-aligned or low-entropy keys (`k << 16`).
- **Heterogeneous (transparent) lookup**:
  - When both `Hash` and `KeyEqual` define `is_transparent` (true for default `vectab::Hash<std::string>` + `std::equal_to<>`), `find`, `contains`, `count`, `at`, `erase`, `find_batch`, and `contains_batch` accept any compatible key type `Q` (such as `std::string_view` or `const char*`) without constructing a temporary `K`.

## Probing and Self-Healing Overflow Invariant

Every key `k` with mixed 64-bit hash `h` follows a deterministic, duplicate-free permutation over all `num_groups = 2^p` groups:

```text
g_0 = (h >> group_shift) & group_mask
step = (h >> 12) | 1                  // guaranteed odd -> coprime to 2^p
g_t = (g_{t-1} + t * step) & group_mask
```

Every group maintains an `OverflowFilter` consisting of 8 independent 4-bit saturating-safe counters (`0..14` exact, `15` saturated), indexed by `bucket(h) = (h >> 7) & 7`.

**Soundness invariant**: For every group `G` and filter bucket `b in [0, 7]`, if `G.counter[b] < 15`, then `G.counter[b]` equals the exact count of currently live keys `x` in the table such that `bucket(mix(x)) == b` and `G` strictly precedes `x`'s resident group along `x`'s probe sequence.

Consequences:
1. **Zero tombstones**: Erasing an element clears its slot immediately and decrements `counter[bucket(h)]` on each predecessor group along its probe path (when `< 15`).
2. **Zero sticky-overflow rot**: Under unbounded insert/erase churn, overflow counters decrement back to `0` as overflowed keys are erased, restoring single-group miss termination without requiring a rehash.
3. **Worst-case collision safety**: If 15+ distinct live keys collide into the exact same `(group, bucket)` pair, the 4-bit counter pins at `15` (stopping decrements until `clear()` or `rehash()`), preserving 100% lookup soundness under adversarial collision attacks.

## Batch Lookup Contract (`find_batch` / `contains_batch`)

- `find_batch(std::span<const Q> keys, std::span<V*> out)` (and `const` overload writing `std::span<const V*>`) resolves each `keys[i]` into `out[i]` (`&value` on hit, `nullptr` on miss), using a bounded software prefetch pipeline to overlap L3/DRAM fetches.
- `contains_batch(std::span<const Q> keys, std::span<std::uint8_t> out) const` writes `1` on hit and `0` on miss.
- **Boundary validation**: If `out.size() != keys.size()`, throws `std::invalid_argument` with no side effects.
- **Pointer validity**: Pointers written into `out` follow the same lifetime and invalidation rules as references returned by `find`.

## Pointer, Reference, and Iterator Invalidation

- **Rehash / `reserve` / `shrink_to_fit` / inserting when `size() == max_size`**: Invalidates all iterators, pointers, and references to keys and values.
- **Insertion without rehash**: Never moves existing elements; all pointers and references to existing keys and values remain valid. Iterators remain valid unless dereferenced across newly mutated group masks during active traversal (do not hold iterators across mutating insertions).
- **Erase (`erase(key)` / `erase(const_iterator)`)**: Never moves any other element and never triggers a rehash. Pointers and references to all non-erased elements remain valid. `erase(const_iterator pos)` returns a valid iterator to the next occupied element (or `end()`).

## Exception Safety and Error Taxonomy

- **Default construction, move construction, move assignment, `swap`, `clear`, `erase(const_iterator)`, destructor**: `noexcept`.
- **`insert`, `emplace`, `try_emplace`, `insert_or_assign`, `rehash`, `reserve`**: Strong exception guarantee. Growth allocates and populates the new table before committing; slot construction completes before metadata or `OverflowFilter` updates are published. If a key/value constructor or hash/equality predicate throws, the table state and invariants remain unchanged.
- **Error types**:
  - `at(key)` throws `std::out_of_range` when `key` is absent.
  - `find_batch` / `contains_batch` throw `std::invalid_argument` when input and output span lengths differ.
  - Allocation failures propagate `std::bad_alloc`.
  - Core code never prints to `stdout` or `stderr`.

## Memory Bounds

- Default-constructed empty tables allocate **0 bytes** on the heap.
- Non-empty tables allocate one single 64-byte-aligned contiguous group array (`num_groups * sizeof(Group)` bytes), reported accurately by `memory_usage_bytes()`.
- Load factor caps: `0.875` (`7/8`) for 7-slot 64-bit direct-SIMD groups and `0.90` for 14-slot 32-bit direct-SIMD and 12-slot tag-SIMD groups.
