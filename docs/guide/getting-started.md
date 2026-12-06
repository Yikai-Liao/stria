# Getting Started

## Requirements

- C++20 compiler: Clang 15+, GCC 11+, or MSVC 2022
- CMake 3.22+
- Google Highway (`>= 1.2.0`): automatically discovered via `find_package(hwy)`, `pkg-config` (`libhwy`), or fetched pinned to `1.2.0` via CMake `FetchContent`.

## Building and Testing

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DSTRIA_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

To run under AddressSanitizer and UndefinedBehaviorSanitizer:

```sh
cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DSTRIA_SANITIZE=ON -DSTRIA_WARNINGS_AS_ERRORS=ON -DBUILD_BENCHMARKS=OFF
cmake --build build-asan --parallel
ctest --test-dir build-asan --output-on-failure
```

## Using `stria::flat_map`, `stria::flat_set`, and `stria::ordered_map`

```cpp
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <stria/stria.hpp>

int main() {
    // 1. Fixed-width integer keys automatically use DirectSimdGroup (64B KeyBlock).
    stria::flat_map<std::uint64_t, std::uint64_t> counts;
    counts.reserve(1024);
    counts.emplace(42ULL, 7ULL);
    counts[99ULL] = 12ULL;

    // 2. Zero-allocation transparent string lookup.
    stria::flat_map<std::string, int> scores;
    scores.emplace("alice", 10);
    bool has_alice = scores.contains(std::string_view{"alice"});

    // 3. Single-pass pipelined DRAM batch lookup (consumes values while hot in L1D).
    std::vector<std::uint64_t> queries = {42ULL, 777ULL, 99ULL};
    std::uint64_t sum = 0;
    static_cast<const decltype(counts)&>(counts).find_batch_each(
        std::span<const std::uint64_t>{queries},
        [&](std::size_t, const std::uint64_t&, const std::uint64_t& v) noexcept { sum += v; },
        [](std::size_t) noexcept {});

    // 4. JIT-ready Python 3.7+ insertion-ordered map.
    stria::ordered_map<std::string, std::uint64_t> env;
    env.emplace("a", 1ULL);
    env.emplace("b", 2ULL);
    const std::uint64_t ver = env.version_tag();
    const std::int32_t idx = env.find_index(std::string_view{"a"});
    env.insert_or_assign("a", 100ULL);  // keeps insertion order & version_tag() == ver
    const bool ic_hit = (env.version_tag() == ver) && (env.value_at_index(idx) == 100ULL);

    // 5. flat_set shares TableCore with zero value storage overhead.
    stria::flat_set<std::uint32_t> seen{1U, 2U, 3U};
    seen.erase(2U);

    return (has_alice && sum == 19ULL && ic_hit && seen.size() == 2U) ? 0 : 1;
}
```

## Bump Arena Allocator (`dct8::lexical_arena` compatible)

Any arena allocator satisfying `stria::ByteAllocator` with `static constexpr bool is_noop_deallocate = true;` plugs directly into `flat_map`, `flat_set`, and `ordered_map` for zero-cost destruction of trivial `(K, V)`:

```cpp
struct BumpArenaAllocator {
    static constexpr bool is_noop_deallocate = true;
    MyLexicalArena* arena = nullptr;

    [[nodiscard]] void* allocate_bytes(std::size_t bytes, std::size_t align) const {
        return arena->allocate_aligned(bytes, align);
    }

    void deallocate_bytes(void*, std::size_t, std::size_t) const noexcept {}
};

using ArenaDict = stria::ordered_map<
    std::uint64_t,
    std::uint64_t,
    stria::Hash<std::uint64_t>,
    std::equal_to<>,
    BumpArenaAllocator>;
```

## Custom Hashers and `is_avalanching`

`stria::Hash<T>` is already avalanching and transparent for strings. If you supply a custom high-entropy hasher (e.g., `wyhash`, `xxh3`, `rapidhash`), declare `using is_avalanching = void;` so `stria` skips its built-in finalizer:

```cpp
struct MyFastHash {
    using is_avalanching = void;
    std::size_t operator()(std::uint64_t x) const noexcept {
        return stria::mix64(x);
    }
};
```

If your hasher does **not** declare `is_avalanching` (such as `std::hash<std::uint64_t>`), `stria` automatically applies `stria::mix64` to defend against structured or stride-aligned keys.
