# Getting Started

## Requirements

- C++20 compiler: Clang 15+, GCC 11+, or MSVC 2022
- CMake 3.22+
- Google Highway (`>= 1.2.0`): automatically discovered via `find_package(hwy)`, `pkg-config` (`libhwy`), or fetched pinned to `1.2.0` via CMake `FetchContent`.

## Building and Testing

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DVECTAB_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

To run under AddressSanitizer and UndefinedBehaviorSanitizer:

```sh
cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DVECTAB_SANITIZE=ON -DVECTAB_WARNINGS_AS_ERRORS=ON -DBUILD_BENCHMARKS=OFF
cmake --build build-asan --parallel
ctest --test-dir build-asan --output-on-failure
```

## Using `vectab::flat_map` and `vectab::flat_set`

```cpp
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <vectab/vectab.hpp>

int main() {
    // 1. Fixed-width integer keys automatically use DirectSimdGroup (64B KeyBlock).
    vectab::flat_map<std::uint64_t, std::uint64_t> counts;
    counts.reserve(1024);
    counts.emplace(42ULL, 7ULL);
    counts[99ULL] = 12ULL;

    if (auto it = counts.find(42ULL); it != counts.end()) {
        it->second += 1;
    }

    // 2. Heterogeneous transparent string lookup (zero temporary std::string allocation).
    vectab::flat_map<std::string, int> scores;
    scores.emplace("alice", 10);
    std::string_view key = "alice";
    bool has_alice = scores.contains(key);  // true, zero allocation

    // 3. flat_set shares the exact same core engine with zero value storage overhead.
    vectab::flat_set<std::uint32_t> seen{1U, 2U, 3U};
    seen.erase(2U);

    // 4. Software-pipelined batch lookup for L3/DRAM-resident tables.
    std::vector<std::uint64_t> queries = {42ULL, 777ULL, 99ULL};
    std::vector<const std::uint64_t*> results(queries.size(), nullptr);
    static_cast<const decltype(counts)&>(counts).find_batch(queries, results);
    return (has_alice && results[0] != nullptr && results[1] == nullptr) ? 0 : 1;
}
```

## Custom Hashers and `is_avalanching`

`vectab::Hash<T>` is already avalanching and transparent for strings. If you supply a custom high-entropy hasher (e.g., `wyhash`, `xxh3`, `rapidhash`), declare `using is_avalanching = void;` so `vectab` skips its built-in finalizer:

```cpp
struct MyFastHash {
    using is_avalanching = void;
    std::size_t operator()(std::uint64_t x) const noexcept {
        return vectab::mix64(x);
    }
};
```

If your hasher does **not** declare `is_avalanching` (such as `std::hash<std::uint64_t>`), `vectab` automatically applies `vectab::mix64` to defend against structured or stride-aligned keys.
