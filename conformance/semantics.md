# stria Semantics and Contracts

This document is the single source of truth for language-agnostic behavior, safety, invalidation, and memory guarantees across all `stria` language implementations.

## Containers and Shared Core

- `flat_map<K, V, Hash, KeyEqual, Allocator>` and `flat_set<K, Hash, KeyEqual, Allocator>` are thin public adapters over `TableCore`. `flat_set<K>` stores an empty zero-size mapped payload (`EmptyValue`) with zero wasted value storage per slot.
- `ordered_map<K, V, Hash, KeyEqual, Allocator>` is a thin public adapter over `OrderedTableCore` sharing `ProbeSeq`, `GroupProber`, `SimdMask`, `TagHeader`, `OverflowFilter`, `Hash`, and `ByteAllocator` with `TableCore`.

## Key, Value, and Entry Requirements

- **Keys (`K`)**: Must be destructible and move-constructible (or copy-constructible when copying the table or falling back on throwing move during rehash). No sentinel key value is ever reserved; every bit pattern of `K` (including `0`, `-1`, `UINT64_MAX`, empty strings, and `nullptr`) is a valid key.
- **Values (`V`)**: Move-only and non-default-constructible types (e.g., `std::unique_ptr<T>`) are fully supported. Unused table slots remain uninitialized storage; `V` is never default-constructed except by `operator[]`.
- **Entry proxy references (`flat_map`, `ordered_map`)**: `iterator::operator*()` returns a lightweight reference proxy (`{ const K& first; V& second; }`, or `const V&` for `const_iterator`). Structured bindings (`for (auto [k, v] : map)`), `it->first`, `it->second`, and `&it->second` (`V*`) work identically across all layouts.
- **Direct references (`flat_set`)**: `flat_set::iterator::operator*()` returns `const K&` directly.

## Hashing, Equality, and Transparent Lookup

- **Avalanching contract (`is_avalanching`)**:
  - `stria::Hash<T>` defines `using is_avalanching = void;` and provides full 64-bit avalanche dispersion for integral types, pointers, enums, and strings (`std::string`, `std::string_view`, `const char*`).
  - If a caller supplies a custom `Hash` type that does **not** declare `is_avalanching` (including `std::hash<uint64_t>`), the engine automatically applies `stria::mix64` before computing group indices, tags, and probe strides.
- **Heterogeneous (transparent) lookup**:
  - When both `Hash` and `KeyEqual` define `is_transparent` (true for default `stria::Hash<std::string>` + `std::equal_to<>`), `find`, `find_index`, `find_index_prehashed`, `contains`, `count`, `at`, `erase`, `find_batch_each`, `find_batch`, and `contains_batch` accept any compatible key type `Q` without constructing a temporary `K`.

## Probing and Self-Healing Overflow Invariant

Every key `k` with mixed 64-bit hash `h` follows a deterministic, duplicate-free permutation over all `num_groups = 2^p` groups driven by `ProbeSeq`:

```text
g_0  = (h >> group_shift) & group_mask
step = (h >> 12) | 1                  // guaranteed odd -> coprime to 2^p
g_t  = (g_{t-1} + t * step) & group_mask
```

Every group maintains an `OverflowFilter` consisting of 8 independent 4-bit saturating-safe counters (`0..14` exact, `15` saturated), indexed by `bucket(h) = (h >> 7) & 7`.

**Soundness invariant**: For every group `G` and filter bucket `b in [0, 7]`, if `G.counter[b] < 15`, then `G.counter[b]` equals the exact count of currently live keys `x` in the table such that `bucket(mix(x)) == b` and `G` strictly precedes `x`'s resident group along `x`'s probe sequence.

Consequences:
1. **Zero tombstones**: Erasing an element clears its slot immediately and decrements `counter[bucket(h)]` on each predecessor group along its probe path (when `< 15`).
2. **Zero sticky-overflow rot**: Under unbounded insert/erase churn, overflow counters decrement back to `0` as overflowed keys are erased, restoring single-group miss termination without requiring a rehash.
3. **Worst-case collision safety**: If 15+ distinct live keys collide into the exact same `(group, bucket)` pair, the 4-bit counter pins at `15` (stopping decrements until `clear()`, compaction, or `rehash()`), preserving 100% lookup soundness under adversarial collision attacks.

## `ordered_map` Python 3.7+ Insertion-Order and JIT Contract

- **Strict insertion order**:
  - Inserting a new key appends to the dense `EntryLog` (`entries_[tail_++]`) and bumps `version_tag_`.
  - Updating an existing key (`insert_or_assign`, `insert_or_assign_index`, `operator[]`, `value_at_index`) overwrites `entries_[idx].value` in place, preserving exact insertion order and **never bumping `version_tag_`**.
  - Erasing a key clears its index slot via `GroupProber::erase_slot_and_heal()` (zero tombstones), destroys `entries_[idx]`, clears its live bit, rewinds trailing dead `tail_`, and bumps `version_tag_`.
  - When `tail_ == entry_cap_` and `size_ * 2 <= entry_cap_`, `ordered_map` compacts live entries in-place while preserving exact relative insertion order and rebuilding fresh zeroed `OverflowFilter`s.
- **Inline small-dict mode (`size <= 12`)**:
  - Tables initialized with `<= 12` entries allocate zero `IndexedTagGroup` blocks and probe an inline 16-byte `TagHeader` directly. Smooth promotion to `IndexedTagGroup` occurs when `tail_ == 12` with `size_ > 6` or on `reserve(> 12)`.
- **JIT inline-cache layout**:
  - `version_tag_` is guaranteed at byte offset `0` (`VERSION_TAG_OFFSET == 0`) and `entries_` is guaranteed at byte offset `8` (`ENTRIES_PTR_OFFSET == 8`) via a standard-layout `JitState` prefix.
  - `find_index(key)` and `find_index_prehashed(key, hash)` return a non-negative `int32_t` index into `entries_data()` on hit or `-1` on miss.
  - As long as `map.version_tag() == cached_version`, `entries_data()[cached_idx]` remains valid and maps to the same key.

## Batch Lookup Contract (`find_batch_each` / `find_batch` / `contains_batch`)

- `find_batch_each(std::span<const Q> keys, OnHit&& on_hit, OnMiss&& on_miss)` is the deep single-pass batch primitive: it overlaps L1D prefetches (`prfm pldl1keep`) across a bounded circular window (`W = 16`) and invokes `on_hit(index, key, value)` immediately while the resident group cache line is hot in L1D, or `on_miss(index)` on miss.
- `find_batch(keys, out)` and `contains_batch(keys, out)` derive directly from the same pipeline and throw `std::invalid_argument` with no side effects if `out.size() != keys.size()`.

## Pluggable `ByteAllocator` Contract

- Any type satisfying `stria::ByteAllocator` (`allocate_bytes(bytes, align)`, `deallocate_bytes(ptr, bytes, align) noexcept`, `static constexpr bool is_noop_deallocate`) can back `flat_map`, `flat_set`, and `ordered_map`.
- When `Allocator::is_noop_deallocate == true`, `deallocate_bytes` is never called; if `(K, V)` are also trivially destructible, the container destructor is a zero-cost no-op. Non-trivial destructors are always invoked regardless of `is_noop_deallocate`.

## Pointer, Reference, and Iterator Invalidation

- **Rehash / `reserve` / `shrink_to_fit` / compaction / inserting at capacity**: Invalidates all iterators, pointers, references, and cached `ordered_map` entry indices (bumping `version_tag_`).
- **Insertion without rehash/compaction**: Never moves existing elements; pointers and references to existing keys and values remain valid.
- **Erase (`erase(key)` / `erase(const_iterator)`)**: Never moves any other element and never triggers a rehash. Pointers and references to all non-erased elements remain valid. `erase(const_iterator pos)` returns a valid iterator to the next live element (or `end()`).

## Exception Safety and Error Taxonomy

- **Default construction, move construction, move assignment, `swap`, `clear`, `erase(const_iterator)`, destructor**: `noexcept`.
- **`insert`, `emplace`, `try_emplace`, `insert_or_assign`, `rehash`, `reserve`**: Strong exception guarantee. Growth allocates and populates new storage before committing; slot construction completes before metadata, `OverflowFilter`, or live-bit updates are published.
- **Error types**:
  - `at(key)` throws `std::out_of_range` when `key` is absent.
  - `find_batch` / `contains_batch` throw `std::invalid_argument` when input and output span lengths differ.
  - `ordered_map::reserve` / growth throws `std::overflow_error` if capacity would exceed `INT32_MAX`.
  - Allocation failures propagate `std::bad_alloc`.
  - Core code never prints to `stdout` or `stderr`.

## Memory Bounds

- Default-constructed empty containers allocate **0 bytes** on the heap.
- `flat_map` / `flat_set` allocate one single 64-byte-aligned contiguous group array (`num_groups * sizeof(Group)` bytes).
- `ordered_map` in small-dict mode allocates only `12 * sizeof(Entry)` bytes (zero index groups); indexed mode allocates one packed `EntryLog + live_words` buffer plus one 64B-aligned `IndexedTagGroup` array.
- Load factor caps: `0.875` (`7/8`) for 7-slot 64-bit `DirectSimdGroup`, and `0.90` for 14-slot 32-bit `DirectSimdGroup`, 12-slot `TagSimdGroup`, and 12-slot `IndexedTagGroup`.
