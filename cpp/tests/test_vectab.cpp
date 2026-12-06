// SPDX-License-Identifier: BSD-2-Clause

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <vectab/vectab.hpp>

namespace {

void check(bool condition, const char* msg) {
    if (!condition) {
        std::fprintf(stderr, "TEST FAILED: %s\n", msg);
        std::abort();
    }
}

void test_layout_invariants() {
    using DirectU64Map = vectab::detail::SelectGroupLayout<std::uint64_t, std::uint64_t, std::equal_to<>>;
    using DirectU64Set = vectab::detail::SelectGroupLayout<std::uint64_t, vectab::detail::EmptyValue, std::equal_to<>>;
    using DirectU32Map = vectab::detail::SelectGroupLayout<std::uint32_t, std::uint32_t, std::equal_to<>>;
    using DirectU32Set = vectab::detail::SelectGroupLayout<std::uint32_t, vectab::detail::EmptyValue, std::equal_to<>>;
    using DirectPtrMap = vectab::detail::SelectGroupLayout<const int*, int, std::equal_to<>>;
    using TagStrMap = vectab::detail::SelectGroupLayout<std::string, std::uint64_t, std::equal_to<>>;
    using TagF64Map = vectab::detail::SelectGroupLayout<double, std::uint64_t, std::equal_to<>>;

    static_assert(DirectU64Map::IS_EXACT_MATCH);
    static_assert(sizeof(DirectU64Map) == 128U);
    static_assert(sizeof(DirectU64Set) == 64U);
    static_assert(DirectU32Map::IS_EXACT_MATCH);
    static_assert(sizeof(DirectU32Map) == 128U);
    static_assert(sizeof(DirectU32Set) == 64U);
    static_assert(DirectPtrMap::IS_EXACT_MATCH);
    static_assert(!TagStrMap::IS_EXACT_MATCH);
    static_assert(!TagF64Map::IS_EXACT_MATCH);
}

void test_sentinel_free_and_basic_ops() {
    vectab::flat_map<std::uint64_t, std::uint64_t> m;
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
    vectab::flat_map<double, int> dm;
    dm.emplace(0.0, 7);
    check(dm.contains(-0.0) && dm.at(-0.0) == 7, "negative zero matches positive zero");

    // Pointer keys.
    int a = 1;
    int b = 2;
    vectab::flat_map<const int*, int> pm;
    pm.emplace(nullptr, 10);
    pm.emplace(&a, 20);
    pm.emplace(&b, 30);
    check(pm.at(nullptr) == 10 && pm.at(&a) == 20 && pm.at(&b) == 30, "pointer keys");
}

void test_differential_u64_map() {
    vectab::flat_map<std::uint64_t, std::uint64_t> dut;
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
            // Erase by iterator.
            auto it = dut.begin();
            const std::uint64_t k = it->first;
            auto next = dut.erase(it);
            oracle.erase(k);
            check((next == dut.end()) == dut.empty(), "erase(it) end check");
        } else if (op == 96U) {
            // Copy & equality check.
            auto copy = dut;
            check(copy == dut, "copy equality");
        } else if (op == 97U) {
            dut.shrink_to_fit();
        }
        check(dut.size() == oracle.size(), "size mismatch");
    }

    // Full iteration equivalence.
    std::size_t iterated = 0;
    for (const auto [k, v] : dut) {
        auto o_it = oracle.find(k);
        check(o_it != oracle.end() && o_it->second == v, "iteration oracle mismatch");
        ++iterated;
    }
    check(iterated == oracle.size(), "iteration count mismatch");
}

void test_differential_u32_and_string_transparent() {
    // 32-bit DirectSimdGroup + heap-owning std::string value.
    vectab::flat_map<std::uint32_t, std::string> u32_map;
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

    // Transparent string_view / const char* lookup & erase on TagSimdGroup.
    vectab::flat_map<std::string, std::uint64_t> smap;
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
    vectab::flat_set<std::uint64_t> s{1ULL, 2ULL, 3ULL, 2ULL};
    check(s.size() == 3U, "init list dedup");
    check(s.contains(1ULL) && s.contains(2ULL) && s.contains(3ULL), "init list contains");
    check(s.erase(2ULL) == 1U && !s.contains(2ULL), "set erase");

    vectab::flat_set<std::string> ss;
    ss.emplace("alpha");
    ss.emplace("beta");
    check(ss.contains(std::string_view{"alpha"}), "set transparent contains");
    check(ss.erase(std::string_view{"alpha"}) == 1U, "set transparent erase");
    check(ss.size() == 1U && *ss.begin() == "beta", "set remaining element");
}

void test_long_horizon_churn_self_healing() {
    constexpr std::size_t WORKING_SET = 4096U;
    vectab::flat_map<std::uint64_t, std::uint64_t> dut;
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

    // 10x table-capacity steady-state insert/erase churn with zero growth.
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
    // Deliberately omits is_avalanching so TableCore must apply mix64 automatically.
    std::size_t operator()(std::uint64_t x) const noexcept { return static_cast<std::size_t>(x); }
};

void test_adversarial_collisions_and_weak_hash() {
    // 1. Total hash collision saturating OverflowFilter 4-bit counters to 15.
    vectab::flat_map<std::uint64_t, std::uint64_t, ConstantCollisionHash> cm;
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

    // 2. Weak identity hash with stride-aligned keys (k << 16).
    vectab::flat_map<std::uint64_t, std::uint64_t, WeakIdentityHash> wm;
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
        vectab::flat_map<std::uint64_t, TrackedMoveOnly> m;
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
        vectab::flat_map<std::string, std::unique_ptr<int>> um;
        um.try_emplace("one", std::make_unique<int>(1));
        um.try_emplace("two", std::make_unique<int>(2));
        check(*um.at(std::string_view{"one"}) == 1, "unique_ptr value");
    }

    // Strong exception safety during try_emplace and rehash.
    {
        ThrowingValue::fail_after = -1;
        vectab::flat_map<std::uint64_t, ThrowingValue> tm;
        for (int i = 0; i < 20; ++i) {
            tm.try_emplace(static_cast<std::uint64_t>(i), i);
        }
        check(ThrowingValue::live_count == 20, "throwing initial count");

        // Inject failure on direct emplace.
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

        // Inject failure partway through rehash copy.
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

void test_batch_lookup() {
    vectab::flat_map<std::uint64_t, std::uint64_t> m;
    for (std::uint64_t i = 0; i < 8192ULL; ++i) {
        m.emplace(i * 2ULL, i * 100ULL + 7ULL);
    }

    std::vector<std::uint64_t> queries(1024U);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        queries[i] = static_cast<std::uint64_t>(i * 3U);  // mix of even hits and odd misses
    }

    std::vector<std::uint64_t*> ptrs(queries.size(), nullptr);
    std::vector<const std::uint64_t*> cptrs(queries.size(), nullptr);
    std::vector<std::uint8_t> present(queries.size(), 0U);

    m.find_batch(queries, ptrs);
    static_cast<const decltype(m)&>(m).find_batch(queries, cptrs);
    m.contains_batch(queries, present);

    for (std::size_t i = 0; i < queries.size(); ++i) {
        const std::uint64_t q = queries[i];
        const bool expected = (q % 2ULL == 0ULL) && (q < 8192ULL * 2ULL);
        check((ptrs[i] != nullptr) == expected, "find_batch hit/miss");
        check(cptrs[i] == ptrs[i], "const find_batch matches mutable");
        check((present[i] != 0U) == expected, "contains_batch hit/miss");
        if (expected) {
            check(*ptrs[i] == (q / 2ULL) * 100ULL + 7ULL, "find_batch value");
        }
    }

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
    vectab::flat_map<std::string, int> sm;
    sm.emplace("alpha", 1);
    sm.emplace("gamma", 3);
    const std::vector<std::string_view> sq = {"alpha", "beta", "gamma"};
    std::vector<const int*> sout(3U, nullptr);
    static_cast<const decltype(sm)&>(sm).find_batch(sq, sout);
    check(sout[0] != nullptr && *sout[0] == 1 && sout[1] == nullptr && sout[2] != nullptr
              && *sout[2] == 3,
          "transparent string_view find_batch");
}

}  // namespace

int main() {
    test_layout_invariants();
    test_sentinel_free_and_basic_ops();
    test_differential_u64_map();
    test_differential_u32_and_string_transparent();
    test_flat_set();
    test_long_horizon_churn_self_healing();
    test_adversarial_collisions_and_weak_hash();
    test_move_only_and_exception_safety();
    test_batch_lookup();
    std::printf("All vectab tests passed.\n");
    return 0;
}
