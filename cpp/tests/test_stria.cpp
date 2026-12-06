// SPDX-License-Identifier: BSD-2-Clause

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <list>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <stria/stria.hpp>

namespace {

void check(bool condition, const char* msg) {
    if (!condition) {
        std::fprintf(stderr, "TEST FAILED: %s\n", msg);
        std::abort();
    }
}

// Reference bump-arena ByteAllocator compatible with lexical/arena allocators (e.g. dct8::lexical_arena).
struct BumpArena {
    std::vector<std::byte> storage;
    std::size_t offset = 0U;
    std::size_t alloc_calls = 0U;
    std::size_t dealloc_calls = 0U;

    explicit BumpArena(std::size_t capacity_bytes) : storage(capacity_bytes) {}

    [[nodiscard]] void* alloc(std::size_t bytes, std::size_t align) {
        const auto base = reinterpret_cast<std::uintptr_t>(storage.data());
        const std::uintptr_t cur = base + offset;
        const std::uintptr_t aligned = (cur + align - 1U) & ~(align - 1U);
        const std::size_t next_off = static_cast<std::size_t>(aligned - base) + bytes;
        if (next_off > storage.size()) {
            throw std::bad_alloc{};
        }
        offset = next_off;
        ++alloc_calls;
        return reinterpret_cast<void*>(aligned);
    }

    void reset() noexcept { offset = 0U; }
};

struct BumpArenaAllocator {
    static constexpr bool is_noop_deallocate = true;
    BumpArena* arena = nullptr;

    BumpArenaAllocator() noexcept = default;
    explicit BumpArenaAllocator(BumpArena* a) noexcept : arena(a) {}

    [[nodiscard]] void* allocate_bytes(std::size_t bytes, std::size_t align) const {
        return arena->alloc(bytes, align);
    }

    void deallocate_bytes(void* /*ptr*/, std::size_t /*bytes*/, std::size_t /*align*/) const noexcept {
        if (arena != nullptr) {
            ++arena->dealloc_calls;
        }
    }
};

static_assert(stria::ByteAllocator<BumpArenaAllocator>);

void test_layout_invariants() {
    using DirectU64Map = stria::detail::SelectGroupLayout<std::uint64_t, std::uint64_t, std::equal_to<>>;
    using DirectU64Set = stria::detail::SelectGroupLayout<std::uint64_t, stria::detail::EmptyValue, std::equal_to<>>;
    using DirectU32Map = stria::detail::SelectGroupLayout<std::uint32_t, std::uint32_t, std::equal_to<>>;
    using DirectU32Set = stria::detail::SelectGroupLayout<std::uint32_t, stria::detail::EmptyValue, std::equal_to<>>;
    using DirectPtrMap = stria::detail::SelectGroupLayout<const int*, int, std::equal_to<>>;
    using TagStrMap = stria::detail::SelectGroupLayout<std::string, std::uint64_t, std::equal_to<>>;
    using TagF64Map = stria::detail::SelectGroupLayout<double, std::uint64_t, std::equal_to<>>;

    static_assert(DirectU64Map::IS_EXACT_MATCH);
    static_assert(sizeof(DirectU64Map) == 128U);
    static_assert(sizeof(DirectU64Set) == 64U);
    static_assert(offsetof(DirectU64Map::KeyBlock, occupied_mask) == 56U);
    static_assert(offsetof(DirectU64Map::KeyBlock, overflow) == 60U);
    static_assert(DirectU32Map::IS_EXACT_MATCH);
    static_assert(sizeof(DirectU32Map) == 128U);
    static_assert(sizeof(DirectU32Set) == 64U);
    static_assert(offsetof(DirectU32Map::KeyBlock, occupied_bits) == 56U);
    static_assert(offsetof(DirectU32Map::KeyBlock, overflow) == 60U);
    static_assert(DirectPtrMap::IS_EXACT_MATCH);
    static_assert(!TagStrMap::IS_EXACT_MATCH);
    static_assert(!TagF64Map::IS_EXACT_MATCH);
    static_assert(sizeof(stria::detail::IndexedTagGroup) == 64U);
    static_assert(alignof(stria::detail::IndexedTagGroup) == 64U);

    // Verify JIT hot header byte offsets on ordered_map.
    stria::ordered_map<std::uint64_t, std::uint64_t> om;
    om.emplace(42ULL, 99ULL);
    const auto* raw = reinterpret_cast<const std::byte*>(&om);
    std::uint64_t raw_ver = 0;
    std::uintptr_t raw_entries = 0;
    std::memcpy(&raw_ver, raw + decltype(om)::VERSION_TAG_OFFSET, sizeof(raw_ver));
    std::memcpy(&raw_entries, raw + decltype(om)::ENTRIES_PTR_OFFSET, sizeof(raw_entries));
    check(raw_ver == om.version_tag(), "JIT offset 0 matches version_tag()");
    check(raw_entries == reinterpret_cast<std::uintptr_t>(om.entries_data()),
          "JIT offset 8 matches entries_data()");
}

void test_hash_bytes_boundaries() {
    std::string buf(256U, '\0');
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<char>((i * 37U + 13U) & 0xFFU);
    }
    // Exercise 0..16, 17..32, 33..48, and >48 (outlined) paths and verify bit sensitivity.
    for (std::size_t len = 0U; len <= 128U; ++len) {
        const std::uint64_t h1 = stria::hash_bytes(buf.data(), len);
        const std::uint64_t h2 = stria::hash_bytes(buf.data(), len);
        check(h1 == h2, "hash_bytes determinism");
        if (len > 0U) {
            std::string mutated = buf.substr(0, len);
            mutated[len - 1U] = static_cast<char>(static_cast<unsigned char>(mutated[len - 1U]) ^ 0x01U);
            const std::uint64_t h3 = stria::hash_bytes(mutated.data(), len);
            check(h1 != h3, "hash_bytes last-byte sensitivity");
            mutated[len - 1U] = static_cast<char>(static_cast<unsigned char>(mutated[len - 1U]) ^ 0x01U);
            mutated[0] = static_cast<char>(static_cast<unsigned char>(mutated[0]) ^ 0x80U);
            const std::uint64_t h4 = stria::hash_bytes(mutated.data(), len);
            check(h1 != h4, "hash_bytes first-byte sensitivity");
        }
    }
}

void test_sentinel_free_and_basic_ops() {
    stria::flat_map<std::uint64_t, std::uint64_t> m;
    check(m.empty() && m.size() == 0U && m.memory_usage_bytes() == 0U, "empty table zero alloc");
    check(m.find(0ULL) == m.end() && !m.contains(0ULL), "empty find");

    const std::vector<std::uint64_t> edge_keys = {
        0ULL,
        1ULL,
        2ULL,
        ~0ULL,
        ~0ULL - 1ULL,
        0x8080808080808080ULL,
        0xFEFEFEFEFEFEFEFEULL,
        0x00000000000000FFULL,
        0xFF00000000000000ULL,
    };

    for (std::size_t i = 0; i < edge_keys.size(); ++i) {
        auto [it, inserted] = m.emplace(edge_keys[i], i + 100ULL);
        check(inserted, "edge key inserted");
        check(it->first == edge_keys[i] && it->second == i + 100ULL, "edge key value");
    }
    for (std::size_t i = 0; i < edge_keys.size(); ++i) {
        check(m.contains(edge_keys[i]), "edge key contains");
        check(m.at(edge_keys[i]) == i + 100ULL, "edge key at");
    }

    // Verify for_each matches iteration.
    std::uint64_t iter_sum = 0;
    for (const auto [k, v] : m) {
        iter_sum += k ^ v;
    }
    std::uint64_t fe_sum = 0;
    m.for_each([&](const std::uint64_t& k, std::uint64_t& v) {
        fe_sum += k ^ v;
        v += 1ULL;
    });
    check(iter_sum == fe_sum, "flat_map for_each matches iteration");
    check(m.at(0ULL) == 101ULL, "flat_map mutable for_each updates value");

    // Heterogeneous integral lookup with negative signed int must never match uint64_t.
    check(!m.contains(-1), "negative int does not match uint64_t");
    check(m.contains(0), "signed 0 matches uint64_t 0");

    // Out-of-range throw on at().
    bool threw = false;
    try {
        (void)m.at(123456789ULL);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    check(threw, "at() throws out_of_range");

    // Floating-point keys use TagSimdGroup so -0.0 == +0.0 is honored.
    stria::flat_map<double, int> dm;
    dm.emplace(0.0, 7);
    check(dm.contains(-0.0) && dm.at(-0.0) == 7, "negative zero matches positive zero");

    // Pointer keys.
    int a = 1;
    int b = 2;
    stria::flat_map<const int*, int> pm;
    pm.emplace(nullptr, 10);
    pm.emplace(&a, 20);
    pm.emplace(&b, 30);
    check(pm.at(nullptr) == 10 && pm.at(&a) == 20 && pm.at(&b) == 30, "pointer keys");
}

void test_differential_u64_map() {
    stria::flat_map<std::uint64_t, std::uint64_t> dut;
    std::unordered_map<std::uint64_t, std::uint64_t> oracle;
    std::mt19937_64 rng(0x123456789ABCDEF0ULL);

    for (int step = 0; step < 50000; ++step) {
        const std::uint64_t op = rng() % 100U;
        const std::uint64_t key = rng() % 4096U;
        const std::uint64_t val = rng();

        if (op < 40U) {
            auto [d_it, d_ins] = dut.emplace(key, val);
            auto [o_it, o_ins] = oracle.emplace(key, val);
            check(d_ins == o_ins, "emplace inserted mismatch");
            check(d_it->second == o_it->second, "emplace value mismatch");
        } else if (op < 55U) {
            auto [d_it, d_ins] = dut.insert_or_assign(key, val);
            auto [o_it, o_ins] = oracle.insert_or_assign(key, val);
            check(d_ins == o_ins, "insert_or_assign inserted mismatch");
            check(d_it->second == o_it->second, "insert_or_assign value mismatch");
        } else if (op < 80U) {
            const std::size_t d_er = dut.erase(key);
            const std::size_t o_er = oracle.erase(key);
            check(d_er == o_er, "erase count mismatch");
        } else if (op < 95U) {
            auto d_it = dut.find(key);
            auto o_it = oracle.find(key);
            check((d_it == dut.end()) == (o_it == oracle.end()), "find presence mismatch");
            if (d_it != dut.end()) {
                check(d_it->second == o_it->second, "find value mismatch");
            }
        } else if (op == 95U && !dut.empty()) {
            auto it = dut.begin();
            const std::uint64_t k = it->first;
            auto next = dut.erase(it);
            oracle.erase(k);
            check((next == dut.end()) == dut.empty(), "erase(it) end check");
        } else if (op == 96U) {
            auto copy = dut;
            check(copy == dut, "copy equality");
        } else if (op == 97U) {
            dut.shrink_to_fit();
        }
        check(dut.size() == oracle.size(), "size mismatch");
    }

    std::size_t iterated = 0;
    for (const auto [k, v] : dut) {
        auto o_it = oracle.find(k);
        check(o_it != oracle.end() && o_it->second == v, "iteration oracle mismatch");
        ++iterated;
    }
    check(iterated == oracle.size(), "iteration count mismatch");
}

void test_differential_u32_and_string_transparent() {
    stria::flat_map<std::uint32_t, std::string> u32_map;
    std::unordered_map<std::uint32_t, std::string> u32_oracle;
    std::mt19937 rng(42U);

    for (int i = 0; i < 15000; ++i) {
        const std::uint32_t k = rng() % 1024U;
        if ((i % 3) != 0) {
            std::string s = "val_" + std::to_string(i);
            u32_map.insert_or_assign(k, s);
            u32_oracle.insert_or_assign(k, s);
        } else {
            check(u32_map.erase(k) == u32_oracle.erase(k), "u32 erase mismatch");
        }
    }
    check(u32_map.size() == u32_oracle.size(), "u32 final size");
    for (const auto& [k, v] : u32_oracle) {
        check(u32_map.at(k) == v, "u32 value mismatch");
    }

    stria::flat_map<std::string, std::uint64_t> smap;
    std::unordered_map<std::string, std::uint64_t> soracle;
    for (std::uint64_t i = 0; i < 4000U; ++i) {
        std::string key = "session_key_" + std::to_string(i) + "_suffix_payload";
        smap.emplace(key, i * 17ULL);
        soracle.emplace(key, i * 17ULL);
    }
    for (std::uint64_t i = 0; i < 4000U; ++i) {
        std::string key = "session_key_" + std::to_string(i) + "_suffix_payload";
        std::string_view sv = key;
        auto it = smap.find(sv);
        check(it != smap.end() && it->second == i * 17ULL, "transparent string_view find");
        if ((i & 1U) == 0U) {
            check(smap.erase(sv) == 1U, "transparent string_view erase");
            soracle.erase(key);
        }
    }
    check(smap.size() == soracle.size(), "string map size after half erase");
    for (const auto& [k, v] : soracle) {
        check(smap.contains(std::string_view{k}) && smap.at(k.c_str()) == v,
              "transparent cstr lookup");
    }
}

void test_flat_set() {
    stria::flat_set<std::uint64_t> s{1ULL, 2ULL, 3ULL, 2ULL};
    check(s.size() == 3U, "init list dedup");
    check(s.contains(1ULL) && s.contains(2ULL) && s.contains(3ULL), "init list contains");
    std::uint64_t sum = 0;
    s.for_each([&](const std::uint64_t& k) { sum += k; });
    check(sum == 6ULL, "flat_set for_each");
    check(s.erase(2ULL) == 1U && !s.contains(2ULL), "set erase");

    stria::flat_set<std::string> ss;
    ss.emplace("alpha");
    ss.emplace("beta");
    check(ss.contains(std::string_view{"alpha"}), "set transparent contains");
    check(ss.erase(std::string_view{"alpha"}) == 1U, "set transparent erase");
    check(ss.size() == 1U && *ss.begin() == "beta", "set remaining element");
}

void test_long_horizon_churn_self_healing() {
    constexpr std::size_t WORKING_SET = 4096U;
    stria::flat_map<std::uint64_t, std::uint64_t> dut;
    std::unordered_map<std::uint64_t, std::uint64_t> oracle;
    dut.reserve(WORKING_SET);

    std::vector<std::uint64_t> live_keys;
    live_keys.reserve(WORKING_SET);
    std::uint64_t next_id = 1ULL;

    for (std::size_t i = 0; i < WORKING_SET; ++i) {
        dut.emplace(next_id, next_id * 3ULL);
        oracle.emplace(next_id, next_id * 3ULL);
        live_keys.push_back(next_id);
        ++next_id;
    }

    const std::size_t initial_buckets = dut.bucket_count();
    std::mt19937_64 rng(0xCAFEBABEULL);

    for (std::size_t step = 0; step < WORKING_SET * 10U; ++step) {
        const std::size_t victim_idx = static_cast<std::size_t>(rng() % WORKING_SET);
        const std::uint64_t victim = live_keys[victim_idx];
        check(dut.erase(victim) == 1U, "churn erase hit");
        check(oracle.erase(victim) == 1U, "oracle churn erase");

        const std::uint64_t fresh = next_id++;
        auto [it, ins] = dut.emplace(fresh, fresh * 3ULL);
        check(ins && it->second == fresh * 3ULL, "churn insert");
        oracle.emplace(fresh, fresh * 3ULL);
        live_keys[victim_idx] = fresh;
    }

    check(dut.bucket_count() == initial_buckets, "churn must not grow or rehash");
    check(dut.size() == oracle.size(), "churn size");
    for (const auto& [k, v] : oracle) {
        auto it = dut.find(k);
        check(it != dut.end() && it->second == v, "post-churn hit verification");
    }
    for (std::uint64_t miss = next_id; miss < next_id + 4096U; ++miss) {
        check(!dut.contains(miss), "post-churn miss verification");
    }
}

struct ConstantCollisionHash {
    using is_avalanching = void;
    std::size_t operator()(std::uint64_t) const noexcept { return 0xDEADBEEFULL; }
};

struct WeakIdentityHash {
    std::size_t operator()(std::uint64_t x) const noexcept { return static_cast<std::size_t>(x); }
};

void test_adversarial_collisions_and_weak_hash() {
    stria::flat_map<std::uint64_t, std::uint64_t, ConstantCollisionHash> cm;
    for (std::uint64_t k = 0; k < 64ULL; ++k) {
        auto [it, ins] = cm.emplace(k, k * 10ULL);
        check(ins && it->second == k * 10ULL, "collision insert");
    }
    for (std::uint64_t k = 0; k < 64ULL; ++k) {
        check(cm.at(k) == k * 10ULL, "collision find hit");
    }
    for (std::uint64_t k = 64ULL; k < 128ULL; ++k) {
        check(!cm.contains(k), "collision find miss terminates");
    }
    for (std::uint64_t k = 0; k < 32ULL; ++k) {
        check(cm.erase(k) == 1U, "collision erase");
    }
    for (std::uint64_t k = 32ULL; k < 64ULL; ++k) {
        check(cm.at(k) == k * 10ULL, "collision remaining hit");
    }
    cm.rehash(cm.bucket_count() * 2U);
    for (std::uint64_t k = 32ULL; k < 64ULL; ++k) {
        check(cm.at(k) == k * 10ULL, "collision post-rehash hit");
    }

    stria::flat_map<std::uint64_t, std::uint64_t, WeakIdentityHash> wm;
    for (std::uint64_t k = 0; k < 5000ULL; ++k) {
        wm.emplace(k << 16U, k);
    }
    for (std::uint64_t k = 0; k < 5000ULL; ++k) {
        check(wm.at(k << 16U) == k, "weak hash stride key hit");
    }
}

struct TrackedMoveOnly {
    static inline int live_count = 0;
    int value;

    explicit TrackedMoveOnly(int v) : value(v) { ++live_count; }
    TrackedMoveOnly(const TrackedMoveOnly&) = delete;
    TrackedMoveOnly& operator=(const TrackedMoveOnly&) = delete;
    TrackedMoveOnly(TrackedMoveOnly&& other) noexcept : value(other.value) {
        other.value = -1;
        ++live_count;
    }
    TrackedMoveOnly& operator=(TrackedMoveOnly&& other) noexcept {
        value = other.value;
        other.value = -1;
        return *this;
    }
    ~TrackedMoveOnly() { --live_count; }
};

struct ThrowingValue {
    static inline int live_count = 0;
    static inline int fail_after = -1;
    int value;

    explicit ThrowingValue(int v) : value(v) {
        if (fail_after == 0) {
            throw std::runtime_error("injected construction failure");
        }
        if (fail_after > 0) {
            --fail_after;
        }
        ++live_count;
    }
    ThrowingValue(const ThrowingValue& other) : value(other.value) {
        if (fail_after == 0) {
            throw std::runtime_error("injected copy failure");
        }
        if (fail_after > 0) {
            --fail_after;
        }
        ++live_count;
    }
    ThrowingValue& operator=(const ThrowingValue&) = default;
    ~ThrowingValue() { --live_count; }
};

void test_move_only_and_exception_safety() {
    {
        stria::flat_map<std::uint64_t, TrackedMoveOnly> m;
        for (int i = 0; i < 500; ++i) {
            auto [it, ins] = m.try_emplace(static_cast<std::uint64_t>(i), i * 2);
            check(ins && it->second.value == i * 2, "move-only try_emplace");
        }
        check(TrackedMoveOnly::live_count == 500, "move-only live count");
        auto moved = std::move(m);
        check(m.empty() && moved.size() == 500U, "move-only map move");
        for (int i = 0; i < 250; ++i) {
            moved.erase(static_cast<std::uint64_t>(i));
        }
        check(TrackedMoveOnly::live_count == 250, "move-only after erase");
    }
    check(TrackedMoveOnly::live_count == 0, "move-only zero leaks");

    {
        stria::flat_map<std::string, std::unique_ptr<int>> um;
        um.try_emplace("one", std::make_unique<int>(1));
        um.try_emplace("two", std::make_unique<int>(2));
        check(*um.at(std::string_view{"one"}) == 1, "unique_ptr value");
    }

    {
        ThrowingValue::fail_after = -1;
        stria::flat_map<std::uint64_t, ThrowingValue> tm;
        for (int i = 0; i < 20; ++i) {
            tm.try_emplace(static_cast<std::uint64_t>(i), i);
        }
        check(ThrowingValue::live_count == 20, "throwing initial count");

        ThrowingValue::fail_after = 0;
        bool threw = false;
        try {
            tm.try_emplace(999ULL, 999);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ThrowingValue::fail_after = -1;
        check(threw && tm.size() == 20U && !tm.contains(999ULL), "strong guarantee on emplace");
        check(ThrowingValue::live_count == 20, "no leaks on emplace throw");

        ThrowingValue::fail_after = 5;
        threw = false;
        try {
            tm.rehash(256U);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ThrowingValue::fail_after = -1;
        check(threw && tm.size() == 20U, "strong guarantee on rehash throw");
        check(ThrowingValue::live_count == 20, "no leaks on rehash throw");
        for (int i = 0; i < 20; ++i) {
            check(tm.at(static_cast<std::uint64_t>(i)).value == i, "intact entries after throw");
        }
    }
    check(ThrowingValue::live_count == 0, "throwing value zero leaks");
}

void test_batch_lookup_and_find_batch_each() {
    stria::flat_map<std::uint64_t, std::uint64_t> m;
    for (std::uint64_t i = 0; i < 8192ULL; ++i) {
        m.emplace(i * 2ULL, i * 100ULL + 7ULL);
    }

    std::vector<std::uint64_t> queries(1024U);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        queries[i] = static_cast<std::uint64_t>(i * 3U);
    }

    std::vector<std::uint64_t*> ptrs(queries.size(), nullptr);
    std::vector<const std::uint64_t*> cptrs(queries.size(), nullptr);
    std::vector<std::uint8_t> present(queries.size(), 0U);

    m.find_batch(queries, ptrs);
    static_cast<const decltype(m)&>(m).find_batch(queries, cptrs);
    m.contains_batch(queries, present);

    std::size_t hits = 0U;
    std::size_t misses = 0U;
    std::uint64_t batch_each_sum = 0ULL;
    static_cast<const decltype(m)&>(m).find_batch_each(
        std::span<const std::uint64_t>{queries},
        [&](std::size_t i, const std::uint64_t& k, const std::uint64_t& v) {
            check(k == queries[i], "find_batch_each key matches query");
            check(&v == cptrs[i], "find_batch_each value address matches find_batch");
            batch_each_sum += v;
            ++hits;
        },
        [&](std::size_t i) {
            check(cptrs[i] == nullptr, "find_batch_each miss agrees with find_batch");
            ++misses;
        });
    check(hits + misses == queries.size(), "find_batch_each accounts for every query");

    std::uint64_t expected_sum = 0ULL;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const std::uint64_t q = queries[i];
        const bool expected = (q % 2ULL == 0ULL) && (q < 8192ULL * 2ULL);
        check((ptrs[i] != nullptr) == expected, "find_batch hit/miss");
        check(cptrs[i] == ptrs[i], "const find_batch matches mutable");
        check((present[i] != 0U) == expected, "contains_batch hit/miss");
        if (expected) {
            check(*ptrs[i] == (q / 2ULL) * 100ULL + 7ULL, "find_batch value");
            expected_sum += *ptrs[i];
        }
    }
    check(batch_each_sum == expected_sum, "find_batch_each digest matches expected");

    // Empty map find_batch_each invokes on_miss for all keys.
    stria::flat_map<std::uint64_t, std::uint64_t> empty_m;
    std::size_t empty_misses = 0U;
    empty_m.find_batch_each(
        std::span<const std::uint64_t>{queries},
        [](std::size_t, const std::uint64_t&, std::uint64_t&) { check(false, "empty hit"); },
        [&](std::size_t) { ++empty_misses; });
    check(empty_misses == queries.size(), "empty map find_batch_each all miss");

    // Mismatched span size throws invalid_argument.
    bool threw = false;
    try {
        std::vector<std::uint64_t*> short_out(10U);
        m.find_batch(queries, short_out);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "find_batch size mismatch throws");

    // Transparent string_view batch lookup.
    stria::flat_map<std::string, int> sm;
    sm.emplace("alpha", 1);
    sm.emplace("gamma", 3);
    const std::vector<std::string_view> sq = {"alpha", "beta", "gamma"};
    std::vector<const int*> sout(3U, nullptr);
    static_cast<const decltype(sm)&>(sm).find_batch(sq, sout);
    check(sout[0] != nullptr && *sout[0] == 1 && sout[1] == nullptr && sout[2] != nullptr
              && *sout[2] == 3,
          "transparent string_view find_batch");
}

// -----------------------------------------------------------------------------
// stria::ordered_map tests (Python 3.7+ insertion order, small-dict, JIT IC, arena)
// -----------------------------------------------------------------------------

void test_ordered_map_small_dict_promotion_and_version_tag() {
    stria::ordered_map<std::string, std::uint64_t> m;
    check(m.empty() && m.size() == 0U && m.memory_usage_bytes() == 0U, "ordered empty zero alloc");
    check(m.version_tag() == 0U, "initial version_tag == 0");

    // Insert 0..12 keys: must stay in inline small-dict mode (zero groups_ allocation).
    std::vector<std::string> expected_order;
    for (std::uint64_t i = 0U; i < 12U; ++i) {
        const std::uint64_t prev_ver = m.version_tag();
        std::string key = "var_" + std::to_string(i);
        auto [it, inserted] = m.emplace(key, i * 10ULL);
        check(inserted, "small-dict insert");
        check(m.version_tag() == prev_ver + 1U, "insert bumps version_tag");
        check(it->second == i * 10ULL, "small-dict inserted value");
        expected_order.push_back(key);
    }
    check(m.capacity() == 12U, "small-dict capacity == 12");
    check(m.memory_usage_bytes() == 12U * sizeof(decltype(m)::entry_type),
          "small-dict allocates zero IndexedTagGroup bytes");

    // Overwriting an existing key preserves insertion order AND does NOT bump version_tag!
    const std::uint64_t ver_before_update = m.version_tag();
    {
        const std::uint64_t h = m.hash_key(std::string_view{"var_3"});
        const std::int32_t idx = m.find_index_prehashed(std::string_view{"var_3"}, h);
        check(idx == 3, "small-dict find_index_prehashed");
        auto [uidx, inserted] = m.insert_or_assign_index("var_3", h, 333ULL);
        check(!inserted && uidx == 3, "insert_or_assign_index updates existing");
        check(m.version_tag() == ver_before_update,
              "updating existing key via insert_or_assign_index must NOT bump version_tag");
        auto [it, ins2] = m.insert_or_assign("var_7", 777ULL);
        check(!ins2 && it->second == 777ULL, "insert_or_assign updates existing");
        check(m.version_tag() == ver_before_update,
              "updating existing key via insert_or_assign must NOT bump version_tag");
        m["var_0"] = 999ULL;
        check(m.version_tag() == ver_before_update,
              "updating existing key via operator[] must NOT bump version_tag");
        check(m.erase(std::string_view{"missing_key"}) == 0U, "erase miss returns 0");
        check(m.version_tag() == ver_before_update, "erase miss does NOT bump version_tag");
    }

    // Verify exact insertion order preserved after updates.
    std::vector<std::string> actual_order;
    for (const auto [k, v] : m) {
        actual_order.push_back(k);
    }
    check(actual_order == expected_order, "small-dict order preserved after updates");

    // Erase 7 keys (leaving 5 <= 6) and insert 1 more -> triggers small-dict in-place compaction
    // WITHOUT promoting to IndexedTagGroup!
    for (int i = 0; i < 7; ++i) {
        const std::uint64_t v = m.version_tag();
        check(m.erase("var_" + std::to_string(i)) == 1U, "small-dict erase");
        check(m.version_tag() == v + 1U, "erase bumps version_tag");
    }
    expected_order.erase(expected_order.begin(), expected_order.begin() + 7);
    m.emplace("var_compacted", 1234ULL);
    expected_order.push_back("var_compacted");
    check(m.capacity() == 12U, "small-dict stayed small after in-place compaction");
    actual_order.clear();
    m.for_each([&](const std::string& k, std::uint64_t) { actual_order.push_back(k); });
    check(actual_order == expected_order, "small-dict in-place compaction preserved order");

    // Fill past 12 keys -> smooth promotion to IndexedTagGroup array!
    for (std::uint64_t i = 100U; i < 120U; ++i) {
        std::string key = "promoted_" + std::to_string(i);
        m.emplace(key, i);
        expected_order.push_back(key);
    }
    check(m.capacity() > 12U, "promoted past small-dict capacity");
    actual_order.clear();
    for (const auto [k, v] : m) {
        actual_order.push_back(k);
    }
    check(actual_order == expected_order, "order preserved across small-to-indexed promotion");

    // Verify JIT inline-cache lookup path (version_tag + find_index + value_at_index).
    const std::uint64_t cached_ver = m.version_tag();
    const std::int32_t cached_idx = m.find_index(std::string_view{"promoted_110"});
    check(cached_idx >= 0, "find_index hit after promotion");
    check(m.version_tag() == cached_ver && m.value_at_index(cached_idx) == 110ULL,
          "JIT IC direct read");
    m.value_at_index(cached_idx) = 555ULL;
    check(m.at(std::string_view{"promoted_110"}) == 555ULL, "JIT IC direct write");

    // Erase down to <= 12 and shrink_to_fit -> returns to small-dict mode!
    while (m.size() > 5U) {
        m.erase(expected_order.front());
        expected_order.erase(expected_order.begin());
    }
    m.shrink_to_fit();
    check(m.capacity() == 12U, "shrink_to_fit returns to small-dict mode");
    actual_order.clear();
    for (const auto [k, v] : m) {
        actual_order.push_back(k);
    }
    check(actual_order == expected_order, "order preserved after shrink_to_fit to small-dict");
}

void test_ordered_map_in_place_compaction_order() {
    stria::ordered_map<std::uint64_t, std::uint64_t> m;
    std::vector<std::uint64_t> expected;
    for (std::uint64_t k = 0; k < 200ULL; ++k) {
        m.emplace(k, k * 5ULL);
        expected.push_back(k);
    }
    // Erase > 50% scattered keys to trigger indexed in-place compaction on subsequent inserts.
    for (std::uint64_t k = 0; k < 200ULL; ++k) {
        if ((k % 3ULL) != 0ULL) {
            check(m.erase(k) == 1U, "compaction setup erase");
        }
    }
    expected.erase(
        std::remove_if(expected.begin(), expected.end(),
                       [](std::uint64_t k) { return (k % 3ULL) != 0ULL; }),
        expected.end());

    const std::size_t cap_before = m.capacity();
    for (std::uint64_t k = 1000ULL; k < 1080ULL; ++k) {
        m.emplace(k, k * 5ULL);
        expected.push_back(k);
    }
    check(m.capacity() == cap_before, "in-place compaction avoided growing capacity");

    std::vector<std::uint64_t> actual;
    for (const auto [k, v] : m) {
        check(v == k * 5ULL, "post-compaction value");
        actual.push_back(k);
    }
    check(actual == expected, "in-place compaction preserved exact insertion order");
}

void test_ordered_map_differential_python_50k() {
    // Reference Python 3.7+ insertion-ordered dict oracle: std::list + index map.
    using Entry = std::pair<std::uint64_t, std::uint64_t>;
    std::list<Entry> oracle_list;
    std::unordered_map<std::uint64_t, std::list<Entry>::iterator> oracle_idx;
    stria::ordered_map<std::uint64_t, std::uint64_t> dut;

    std::mt19937_64 rng(0x9876543210FEDCBAULL);

    auto assert_exact_order = [&]() {
        check(dut.size() == oracle_list.size(), "ordered diff size mismatch");
        auto oit = oracle_list.begin();
        for (const auto [k, v] : dut) {
            check(oit != oracle_list.end(), "ordered diff iterator length");
            check(k == oit->first && v == oit->second, "ordered diff exact key/value order");
            ++oit;
        }
        check(oit == oracle_list.end(), "ordered diff exact end");

        // Also check for_each agrees identically.
        oit = oracle_list.begin();
        dut.for_each([&](const std::uint64_t& k, const std::uint64_t& v) {
            check(oit != oracle_list.end() && k == oit->first && v == oit->second,
                  "ordered diff for_each order");
            ++oit;
        });
        check(oit == oracle_list.end(), "ordered diff for_each end");
    };

    for (int step = 0; step < 50000; ++step) {
        const std::uint64_t op = rng() % 100U;
        const std::uint64_t key = rng() % 512U;
        const std::uint64_t val = rng();

        if (op < 35U) {
            // emplace
            auto [d_it, d_ins] = dut.emplace(key, val);
            auto o_found = oracle_idx.find(key);
            if (o_found == oracle_idx.end()) {
                check(d_ins, "ordered emplace should insert");
                oracle_list.emplace_back(key, val);
                oracle_idx.emplace(key, std::prev(oracle_list.end()));
                check(d_it->second == val, "ordered emplace value");
            } else {
                check(!d_ins, "ordered emplace duplicate");
                check(d_it->second == o_found->second->second, "ordered emplace existing value");
            }
        } else if (op < 55U) {
            // insert_or_assign_index (prehashed): must NOT change order or bump version_tag on update!
            const std::uint64_t prev_ver = dut.version_tag();
            const std::uint64_t h = dut.hash_key(key);
            auto [idx, d_ins] = dut.insert_or_assign_index(key, h, val);
            auto o_found = oracle_idx.find(key);
            if (o_found == oracle_idx.end()) {
                check(d_ins, "insert_or_assign_index new");
                check(dut.version_tag() != prev_ver, "insert bumps version_tag");
                oracle_list.emplace_back(key, val);
                oracle_idx.emplace(key, std::prev(oracle_list.end()));
            } else {
                check(!d_ins, "insert_or_assign_index update");
                check(dut.version_tag() == prev_ver, "update keeps version_tag unchanged");
                o_found->second->second = val;
            }
            check(dut.value_at_index(idx) == val, "value_at_index matches");
        } else if (op < 80U) {
            // erase by key
            const std::size_t d_er = dut.erase(key);
            auto o_found = oracle_idx.find(key);
            if (o_found == oracle_idx.end()) {
                check(d_er == 0U, "ordered erase miss");
            } else {
                check(d_er == 1U, "ordered erase hit");
                oracle_list.erase(o_found->second);
                oracle_idx.erase(o_found);
            }
        } else if (op < 95U) {
            // find_index / find
            const std::int32_t idx = dut.find_index(key);
            auto o_found = oracle_idx.find(key);
            if (o_found == oracle_idx.end()) {
                check(idx < 0, "ordered find_index miss");
            } else {
                check(idx >= 0 && dut.value_at_index(idx) == o_found->second->second,
                      "ordered find_index hit");
            }
        } else if (op == 95U && !dut.empty()) {
            // erase(begin())
            auto it = dut.begin();
            const std::uint64_t k = it->first;
            auto next = dut.erase(it);
            auto o_found = oracle_idx.find(k);
            check(o_found != oracle_idx.end() && o_found->second == oracle_list.begin(),
                  "erase(begin) matches oracle front");
            oracle_list.erase(o_found->second);
            oracle_idx.erase(o_found);
            if (oracle_list.empty()) {
                check(next == dut.end(), "erase last returns end()");
            } else {
                check(next != dut.end() && next->first == oracle_list.front().first,
                      "erase(begin) returns next in insertion order");
            }
        } else if (op == 96U) {
            // copy preserves exact insertion order
            auto copy = dut;
            check(copy == dut, "ordered copy equality");
            auto oit = oracle_list.begin();
            for (const auto [k, v] : copy) {
                check(k == oit->first && v == oit->second, "ordered copy exact order");
                ++oit;
            }
        } else if (op == 97U) {
            dut.shrink_to_fit();
        }

        if ((step % 500) == 0) {
            assert_exact_order();
        }
    }
    assert_exact_order();
}

void test_bump_arena_and_ordered_exception_safety() {
    // 1. Trivial (K, V) on BumpArenaAllocator (is_noop_deallocate = true): zero dealloc calls!
    BumpArena arena(1024U * 1024U);
    {
        stria::ordered_map<std::uint64_t,
                           std::uint64_t,
                           stria::Hash<std::uint64_t>,
                           std::equal_to<>,
                           BumpArenaAllocator>
            am(0U, stria::Hash<std::uint64_t>{}, std::equal_to<>{}, BumpArenaAllocator(&arena));
        for (std::uint64_t i = 0; i < 200ULL; ++i) {
            am.emplace(i, i * 7ULL);
        }
        for (std::uint64_t i = 0; i < 200ULL; ++i) {
            check(am.at(i) == i * 7ULL, "arena ordered_map lookup");
        }

        stria::flat_map<std::uint64_t,
                        std::uint64_t,
                        stria::Hash<std::uint64_t>,
                        std::equal_to<>,
                        BumpArenaAllocator>
            fm(0U, stria::Hash<std::uint64_t>{}, std::equal_to<>{}, BumpArenaAllocator(&arena));
        for (std::uint64_t i = 0; i < 200ULL; ++i) {
            fm.emplace(i, i * 11ULL);
        }
        check(fm.at(199ULL) == 199ULL * 11ULL, "arena flat_map lookup");
    }
    check(arena.alloc_calls > 0U, "arena served allocations");
    check(arena.dealloc_calls == 0U, "is_noop_deallocate skipped deallocate_bytes");

    // 2. Non-trivial TrackedMoveOnly on BumpArenaAllocator: destructors STILL run, zero leaks!
    arena.reset();
    {
        stria::ordered_map<std::uint64_t,
                           TrackedMoveOnly,
                           stria::Hash<std::uint64_t>,
                           std::equal_to<>,
                           BumpArenaAllocator>
            tm(0U, stria::Hash<std::uint64_t>{}, std::equal_to<>{}, BumpArenaAllocator(&arena));
        for (int i = 0; i < 64; ++i) {
            tm.try_emplace(static_cast<std::uint64_t>(i), i * 3);
        }
        check(TrackedMoveOnly::live_count == 64, "arena move-only live count");
    }
    check(TrackedMoveOnly::live_count == 0, "arena move-only destructors invoked cleanly");
    check(arena.dealloc_calls == 0U, "arena move-only skipped deallocate_bytes");

    // 3. Strong exception safety on ordered_map growth & emplace.
    {
        ThrowingValue::fail_after = -1;
        stria::ordered_map<std::uint64_t, ThrowingValue> om;
        for (int i = 0; i < 15; ++i) {
            om.try_emplace(static_cast<std::uint64_t>(i), i);
        }
        check(ThrowingValue::live_count == 15, "ordered throwing initial count");

        ThrowingValue::fail_after = 0;
        bool threw = false;
        try {
            om.try_emplace(999ULL, 999);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ThrowingValue::fail_after = -1;
        check(threw && om.size() == 15U && !om.contains(999ULL),
              "ordered strong guarantee on emplace");
        check(ThrowingValue::live_count == 15, "ordered zero leaks on emplace throw");

        ThrowingValue::fail_after = 5;
        threw = false;
        try {
            om.reserve(256U);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ThrowingValue::fail_after = -1;
        check(threw && om.size() == 15U, "ordered strong guarantee on reserve throw");
        check(ThrowingValue::live_count == 15, "ordered zero leaks on reserve throw");
        int expected_k = 0;
        for (const auto [k, v] : om) {
            check(k == static_cast<std::uint64_t>(expected_k) && v.value == expected_k,
                  "ordered intact order after throw");
            ++expected_k;
        }
    }
    check(ThrowingValue::live_count == 0, "ordered throwing zero leaks");
}

}  // namespace

int main() {
    test_layout_invariants();
    test_hash_bytes_boundaries();
    test_sentinel_free_and_basic_ops();
    test_differential_u64_map();
    test_differential_u32_and_string_transparent();
    test_flat_set();
    test_long_horizon_churn_self_healing();
    test_adversarial_collisions_and_weak_hash();
    test_move_only_and_exception_safety();
    test_batch_lookup_and_find_batch_each();
    test_ordered_map_small_dict_promotion_and_version_tag();
    test_ordered_map_in_place_compaction_order();
    test_ordered_map_differential_python_50k();
    test_bump_arena_and_ordered_exception_safety();
    std::printf("All stria tests passed.\n");
    return 0;
}
