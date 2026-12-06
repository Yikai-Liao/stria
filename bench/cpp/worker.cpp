// SPDX-License-Identifier: BSD-2-Clause

#include "benchkit.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <ankerl/unordered_dense.h>
#include <emhash/hash_table8.hpp>
#include <parallel_hashmap/phmap.h>

#include <stria/stria.hpp>

namespace {

// Lightweight per-container heap byte tracker for STL-allocator peers.
struct AllocCounter {
    std::int64_t live_bytes = 0;
    std::int64_t peak_bytes = 0;
};

template <typename T>
class TrackingAllocator {
public:
    using value_type = T;
    AllocCounter* counter = nullptr;

    TrackingAllocator() noexcept = default;
    explicit TrackingAllocator(AllocCounter* c) noexcept : counter(c) {}

    template <typename U>
    TrackingAllocator(const TrackingAllocator<U>& other) noexcept : counter(other.counter) {}

    [[nodiscard]] T* allocate(std::size_t n) {
        const std::size_t bytes = n * sizeof(T);
        if (counter != nullptr) {
            counter->live_bytes += static_cast<std::int64_t>(bytes);
            if (counter->live_bytes > counter->peak_bytes) {
                counter->peak_bytes = counter->live_bytes;
            }
        }
        return std::allocator<T>{}.allocate(n);
    }

    void deallocate(T* p, std::size_t n) noexcept {
        const std::size_t bytes = n * sizeof(T);
        if (counter != nullptr) {
            counter->live_bytes -= static_cast<std::int64_t>(bytes);
        }
        std::allocator<T>{}.deallocate(p, n);
    }

    template <typename U>
    bool operator==(const TrackingAllocator<U>& other) const noexcept {
        return counter == other.counter;
    }
};

// Reusable stack/heap bump arena modeling lexical arena allocation (is_noop_deallocate = true).
struct BenchBumpArena {
    std::vector<std::byte> storage;
    std::size_t offset = 0U;

    explicit BenchBumpArena(std::size_t bytes) : storage(bytes) {}

    [[nodiscard]] void* alloc(std::size_t bytes, std::size_t align) noexcept {
        const auto base = reinterpret_cast<std::uintptr_t>(storage.data());
        const std::uintptr_t cur = base + offset;
        const std::uintptr_t aligned = (cur + align - 1U) & ~(align - 1U);
        offset = static_cast<std::size_t>(aligned - base) + bytes;
        return reinterpret_cast<void*>(aligned);
    }

    void reset() noexcept { offset = 0U; }
};

struct BenchArenaAllocator {
    static constexpr bool is_noop_deallocate = true;
    BenchBumpArena* arena = nullptr;

    BenchArenaAllocator() noexcept = default;
    explicit BenchArenaAllocator(BenchBumpArena* a) noexcept : arena(a) {}

    [[nodiscard]] void* allocate_bytes(std::size_t bytes, std::size_t align) const noexcept {
        return arena->alloc(bytes, align);
    }

    void deallocate_bytes(void*, std::size_t, std::size_t) const noexcept {}
};

// Authentic CPython 3.7+ compact insertion-ordered dict reference (dk_indices with DKIX_EMPTY=-1
// and DKIX_DUMMY=-2 tombstones + perturbation probing + dense dk_entries).
class CPythonCompactDict {
public:
    static constexpr std::int32_t DKIX_EMPTY = -1;
    static constexpr std::int32_t DKIX_DUMMY = -2;

    struct Entry {
        std::uint64_t hash = 0;
        std::uint64_t first = 0;
        std::uint64_t second = 0;
        bool live = false;
    };

    CPythonCompactDict() = default;

    void reserve(std::size_t n) {
        if (n == 0U) return;
        std::size_t min_idx = std::bit_ceil((n * 3U) / 2U + 1U);
        if (min_idx < 8U) min_idx = 8U;
        if (min_idx > indices_.size()) {
            rebuild(min_idx);
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return used_; }

    [[nodiscard]] std::int64_t memory_usage_bytes() const noexcept {
        return static_cast<std::int64_t>(indices_.capacity() * sizeof(std::int32_t)
                                         + entries_.capacity() * sizeof(Entry));
    }

    [[nodiscard]] const Entry* find_entry(std::uint64_t key) const noexcept {
        if (indices_.empty()) return nullptr;
        const std::uint64_t h = stria::mix64(key);
        const std::size_t mask = indices_.size() - 1U;
        std::size_t i = static_cast<std::size_t>(h & mask);
        std::uint64_t perturb = h;
        for (;;) {
            const std::int32_t ix = indices_[i];
            if (ix == DKIX_EMPTY) return nullptr;
            if (ix >= 0) {
                const Entry& e = entries_[static_cast<std::size_t>(ix)];
                if (e.hash == h && e.first == key) return &e;
            }
            perturb >>= 5U;
            i = ((i * 5U) + static_cast<std::size_t>(perturb) + 1U) & mask;
        }
    }

    void insert_or_assign(std::uint64_t key, std::uint64_t val) {
        if (indices_.empty()) {
            rebuild(8U);
        }
        const std::uint64_t h = stria::mix64(key);
        const std::size_t mask = indices_.size() - 1U;
        std::size_t i = static_cast<std::size_t>(h & mask);
        std::uint64_t perturb = h;
        std::size_t first_dummy = mask + 1U;
        for (;;) {
            const std::int32_t ix = indices_[i];
            if (ix == DKIX_EMPTY) {
                if (usable_ == 0U) {
                    const std::size_t next_sz = (used_ * 3U >= indices_.size())
                                                    ? (indices_.size() * 2U)
                                                    : indices_.size();
                    rebuild(next_sz);
                    insert_unique_after_rebuild(h, key, val);
                    return;
                }
                const std::size_t slot = (first_dummy <= mask) ? first_dummy : i;
                const auto entry_ix = static_cast<std::int32_t>(entries_.size());
                entries_.push_back(Entry{h, key, val, true});
                indices_[slot] = entry_ix;
                ++used_;
                --usable_;
                return;
            }
            if (ix == DKIX_DUMMY) {
                if (first_dummy > mask) first_dummy = i;
            } else {
                Entry& e = entries_[static_cast<std::size_t>(ix)];
                if (e.hash == h && e.first == key) {
                    e.second = val;
                    return;
                }
            }
            perturb >>= 5U;
            i = ((i * 5U) + static_cast<std::size_t>(perturb) + 1U) & mask;
        }
    }

    void emplace(std::uint64_t key, std::uint64_t val) { insert_or_assign(key, val); }

    std::size_t erase(std::uint64_t key) noexcept {
        if (indices_.empty()) return 0U;
        const std::uint64_t h = stria::mix64(key);
        const std::size_t mask = indices_.size() - 1U;
        std::size_t i = static_cast<std::size_t>(h & mask);
        std::uint64_t perturb = h;
        for (;;) {
            const std::int32_t ix = indices_[i];
            if (ix == DKIX_EMPTY) return 0U;
            if (ix >= 0) {
                Entry& e = entries_[static_cast<std::size_t>(ix)];
                if (e.hash == h && e.first == key) {
                    indices_[i] = DKIX_DUMMY;
                    e.live = false;
                    --used_;
                    return 1U;
                }
            }
            perturb >>= 5U;
            i = ((i * 5U) + static_cast<std::size_t>(perturb) + 1U) & mask;
        }
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        for (const Entry& e : entries_) {
            if (e.live) {
                fn(e.first, e.second);
            }
        }
    }

private:
    void insert_unique_after_rebuild(std::uint64_t h, std::uint64_t key, std::uint64_t val) {
        const std::size_t mask = indices_.size() - 1U;
        std::size_t i = static_cast<std::size_t>(h & mask);
        std::uint64_t perturb = h;
        while (indices_[i] != DKIX_EMPTY) {
            perturb >>= 5U;
            i = ((i * 5U) + static_cast<std::size_t>(perturb) + 1U) & mask;
        }
        const auto entry_ix = static_cast<std::int32_t>(entries_.size());
        entries_.push_back(Entry{h, key, val, true});
        indices_[i] = entry_ix;
        ++used_;
        --usable_;
    }

    void rebuild(std::size_t new_n_indices) {
        std::vector<Entry> compact;
        compact.reserve((new_n_indices * 2U) / 3U);
        for (const Entry& e : entries_) {
            if (e.live) compact.push_back(e);
        }
        indices_.assign(new_n_indices, DKIX_EMPTY);
        const std::size_t mask = new_n_indices - 1U;
        for (std::size_t idx = 0; idx < compact.size(); ++idx) {
            const std::uint64_t h = compact[idx].hash;
            std::size_t i = static_cast<std::size_t>(h & mask);
            std::uint64_t perturb = h;
            while (indices_[i] != DKIX_EMPTY) {
                perturb >>= 5U;
                i = ((i * 5U) + static_cast<std::size_t>(perturb) + 1U) & mask;
            }
            indices_[i] = static_cast<std::int32_t>(idx);
        }
        entries_ = std::move(compact);
        used_ = entries_.size();
        const std::size_t max_usable = (new_n_indices * 2U) / 3U;
        usable_ = max_usable > used_ ? max_usable - used_ : 0U;
    }

    std::vector<std::int32_t> indices_{};
    std::vector<Entry> entries_{};
    std::size_t used_ = 0U;
    std::size_t usable_ = 0U;
};

struct TransparentStringHash {
    using is_transparent = void;
    using is_avalanching = void;

    std::size_t operator()(std::string_view sv) const noexcept {
        return static_cast<std::size_t>(stria::hash_bytes(sv.data(), sv.size()));
    }
    std::size_t operator()(const std::string& s) const noexcept {
        return static_cast<std::size_t>(stria::hash_bytes(s.data(), s.size()));
    }
};

enum class ImplKind {
    Stria,
    StriaArena,
    CPythonDict,
    UnorderedDense,
    Phmap,
    Emhash8,
    StdUnordered,
};

ImplKind parse_impl(std::string_view col) {
    if (col.starts_with("stria-arena/")) return ImplKind::StriaArena;
    if (col.starts_with("stria/")) return ImplKind::Stria;
    if (col.starts_with("cpython-dict/")) return ImplKind::CPythonDict;
    if (col.starts_with("unordered-dense/")) return ImplKind::UnorderedDense;
    if (col.starts_with("phmap/")) return ImplKind::Phmap;
    if (col.starts_with("emhash8/")) return ImplKind::Emhash8;
    if (col.starts_with("std-unordered/")) return ImplKind::StdUnordered;
    throw std::runtime_error("Unknown implementation column: " + std::string(col));
}

template <typename K, typename V>
struct MapTraits;

template <>
struct MapTraits<std::uint64_t, std::uint64_t> {
    using StriaMap = stria::flat_map<std::uint64_t, std::uint64_t>;
    using StriaOrdered = stria::ordered_map<std::uint64_t, std::uint64_t>;
    using StriaOrderedArena = stria::ordered_map<std::uint64_t,
                                                 std::uint64_t,
                                                 stria::Hash<std::uint64_t>,
                                                 std::equal_to<>,
                                                 BenchArenaAllocator>;
    using DenseMap = ankerl::unordered_dense::map<
        std::uint64_t,
        std::uint64_t,
        ankerl::unordered_dense::hash<std::uint64_t>,
        std::equal_to<std::uint64_t>,
        TrackingAllocator<std::pair<std::uint64_t, std::uint64_t>>>;
    using PhmapMap = phmap::flat_hash_map<
        std::uint64_t,
        std::uint64_t,
        phmap::Hash<std::uint64_t>,
        phmap::EqualTo<std::uint64_t>,
        TrackingAllocator<std::pair<const std::uint64_t, std::uint64_t>>>;
    using EmhashMap = emhash8::HashMap<std::uint64_t, std::uint64_t>;
    using StdMap = std::unordered_map<
        std::uint64_t,
        std::uint64_t,
        std::hash<std::uint64_t>,
        std::equal_to<std::uint64_t>,
        TrackingAllocator<std::pair<const std::uint64_t, std::uint64_t>>>;
};

template <>
struct MapTraits<std::string, std::uint64_t> {
    using StriaMap = stria::flat_map<std::string, std::uint64_t>;
    using DenseMap = ankerl::unordered_dense::map<
        std::string,
        std::uint64_t,
        TransparentStringHash,
        std::equal_to<>,
        TrackingAllocator<std::pair<std::string, std::uint64_t>>>;
    using PhmapMap = phmap::flat_hash_map<
        std::string,
        std::uint64_t,
        TransparentStringHash,
        std::equal_to<>,
        TrackingAllocator<std::pair<const std::string, std::uint64_t>>>;
    using EmhashMap = emhash8::HashMap<std::string, std::uint64_t, TransparentStringHash>;
    using StdMap = std::unordered_map<
        std::string,
        std::uint64_t,
        TransparentStringHash,
        std::equal_to<>,
        TrackingAllocator<std::pair<const std::string, std::uint64_t>>>;
};

template <typename EmMap>
std::int64_t estimate_emhash_bytes(const EmMap& m) noexcept {
    const std::size_t bc = m.bucket_count();
    return static_cast<std::int64_t>(
        bc * (sizeof(typename EmMap::value_type) + sizeof(std::uint32_t) * 2U));
}

std::vector<std::uint64_t> make_unique_u64_keys(std::size_t n, std::uint64_t seed) {
    std::vector<std::uint64_t> keys(n);
    for (std::size_t i = 0; i < n; ++i) {
        keys[i] =
            benchkit::mix64(seed * 0x9e3779b97f4a7c15ULL + static_cast<std::uint64_t>(i) + 1ULL);
    }
    return keys;
}

std::vector<std::string> make_unique_strings(std::size_t n, std::uint64_t seed) {
    std::vector<std::string> out;
    out.reserve(n);
    char buf[32];
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t h = benchkit::mix64(seed + static_cast<std::uint64_t>(i));
        std::snprintf(buf, sizeof(buf), "k_%016llx_%06zx", static_cast<unsigned long long>(h), i);
        out.emplace_back(buf);
    }
    return out;
}

// -----------------------------------------------------------------------------
// 1 & 2. Scalar Lookup (Hit / Miss / Zipf / High-Load / DRAM) for u64
// -----------------------------------------------------------------------------
template <typename MapT, bool UseTracker>
class LookupU64Kernel final : public benchkit::Kernel {
public:
    LookupU64Kernel(std::size_t table_n,
                    std::size_t query_n,
                    bool hits,
                    bool zipf,
                    std::uint64_t seed)
        : map_(construct_map()) {
        auto keys = make_unique_u64_keys(table_n, seed);
        map_.reserve(table_n);
        for (std::size_t i = 0; i < table_n; ++i) {
            map_.emplace(keys[i], keys[i] ^ 0xA5A5A5A55A5A5A5AULL);
        }

        queries_.resize(query_n);
        std::mt19937_64 rng(seed ^ 0x55AAULL);
        if (hits && zipf) {
            std::vector<double> cdf(table_n);
            double sum = 0.0;
            for (std::size_t i = 0; i < table_n; ++i) {
                sum += 1.0 / std::pow(static_cast<double>(i + 1U), 1.05);
                cdf[i] = sum;
            }
            std::uniform_real_distribution<double> dist(0.0, sum);
            for (std::size_t i = 0; i < query_n; ++i) {
                const double u = dist(rng);
                const auto idx = static_cast<std::size_t>(
                    std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                queries_[i] = keys[idx < table_n ? idx : table_n - 1U];
            }
        } else if (hits) {
            for (std::size_t i = 0; i < query_n; ++i) {
                queries_[i] = keys[static_cast<std::size_t>(rng() % table_n)];
            }
        } else {
            for (std::size_t i = 0; i < query_n; ++i) {
                queries_[i] = benchkit::mix64(seed + 0x99999999ULL + static_cast<std::uint64_t>(i));
            }
        }

        std::uint64_t acc = 0;
        for (std::uint64_t q : queries_) {
            auto it = map_.find(q);
            if (it != map_.end()) acc += it->second;
            else acc ^= 0x10101010ULL;
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t acc = 0;
        for (std::size_t b = 0; b < batch; ++b) {
            acc = 0;
            for (std::uint64_t q : queries_) {
                auto it = map_.find(q);
                if (it != map_.end()) acc += it->second;
                else acc ^= 0x10101010ULL;
            }
            benchkit::do_not_optimize(acc);
        }
        last_ = acc;
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) {
            return {.ok = false, .error = "LookupU64 digest mismatch"};
        }
        std::int64_t bytes = -1;
        if constexpr (requires(const MapT& m) { m.memory_usage_bytes(); }) {
            bytes = static_cast<std::int64_t>(map_.memory_usage_bytes());
        } else if constexpr (UseTracker) {
            bytes = counter_.peak_bytes;
        } else if constexpr (requires(const MapT& m) { m.bucket_count(); }) {
            bytes = estimate_emhash_bytes(map_);
        }
        return {.ok = true, .digest = last_, .peak_extra_bytes = bytes};
    }

private:
    MapT construct_map() {
        if constexpr (UseTracker) {
            return MapT(0, typename MapT::hasher{}, typename MapT::key_equal{},
                        typename MapT::allocator_type(&counter_));
        } else {
            return MapT{};
        }
    }

    AllocCounter counter_{};
    MapT map_;
    std::vector<std::uint64_t> queries_{};
    std::uint64_t expected_ = 0;
    std::uint64_t last_ = 0;
};

std::unique_ptr<benchkit::Kernel> make_lookup_u64(std::string_view col,
                                                  std::size_t table_n,
                                                  std::size_t query_n,
                                                  bool hits,
                                                  bool zipf,
                                                  std::uint64_t seed) {
    using T = MapTraits<std::uint64_t, std::uint64_t>;
    switch (parse_impl(col)) {
        case ImplKind::Stria:
            return std::make_unique<LookupU64Kernel<T::StriaMap, false>>(
                table_n, query_n, hits, zipf, seed);
        case ImplKind::UnorderedDense:
            return std::make_unique<LookupU64Kernel<T::DenseMap, true>>(
                table_n, query_n, hits, zipf, seed);
        case ImplKind::Phmap:
            return std::make_unique<LookupU64Kernel<T::PhmapMap, true>>(
                table_n, query_n, hits, zipf, seed);
        case ImplKind::Emhash8:
            return std::make_unique<LookupU64Kernel<T::EmhashMap, false>>(
                table_n, query_n, hits, zipf, seed);
        case ImplKind::StdUnordered:
            return std::make_unique<LookupU64Kernel<T::StdMap, true>>(
                table_n, query_n, hits, zipf, seed);
        default:
            throw std::runtime_error("unsupported column for lookup_u64");
    }
}

// -----------------------------------------------------------------------------
// 1b & 2b. Heterogeneous string_view Lookup (Hit / Miss)
// -----------------------------------------------------------------------------
template <typename MapT, bool UseTracker, bool TransparentFind>
class LookupStringKernel final : public benchkit::Kernel {
public:
    LookupStringKernel(std::size_t table_n, std::size_t query_n, bool hits, std::uint64_t seed)
        : map_(construct_map()) {
        owned_keys_ = make_unique_strings(table_n, seed);
        map_.reserve(table_n);
        for (std::size_t i = 0; i < table_n; ++i) {
            map_.emplace(owned_keys_[i], static_cast<std::uint64_t>(i * 31U + 7U));
        }

        std::mt19937_64 rng(seed ^ 0xBEEFULL);
        if (hits) {
            views_.reserve(query_n);
            for (std::size_t i = 0; i < query_n; ++i) {
                views_.emplace_back(owned_keys_[static_cast<std::size_t>(rng() % table_n)]);
            }
        } else {
            miss_keys_ = make_unique_strings(query_n, seed + 0x7777777ULL);
            views_.reserve(query_n);
            for (const auto& s : miss_keys_) {
                views_.emplace_back(s);
            }
        }

        std::uint64_t acc = 0;
        for (std::string_view sv : views_) {
            if constexpr (TransparentFind) {
                auto it = map_.find(sv);
                if (it != map_.end()) acc += it->second;
                else acc ^= 0x33333333ULL;
            } else {
                std::string tmp(sv);
                auto it = map_.find(tmp);
                if (it != map_.end()) acc += it->second;
                else acc ^= 0x33333333ULL;
            }
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t acc = 0;
        for (std::size_t b = 0; b < batch; ++b) {
            acc = 0;
            for (std::string_view sv : views_) {
                if constexpr (TransparentFind) {
                    auto it = map_.find(sv);
                    if (it != map_.end()) acc += it->second;
                    else acc ^= 0x33333333ULL;
                } else {
                    std::string tmp(sv);
                    auto it = map_.find(tmp);
                    if (it != map_.end()) acc += it->second;
                    else acc ^= 0x33333333ULL;
                }
            }
            benchkit::do_not_optimize(acc);
        }
        last_ = acc;
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) {
            return {.ok = false, .error = "LookupString digest mismatch"};
        }
        std::int64_t bytes = -1;
        if constexpr (requires(const MapT& m) { m.memory_usage_bytes(); }) {
            bytes = static_cast<std::int64_t>(map_.memory_usage_bytes());
        } else if constexpr (UseTracker) {
            bytes = counter_.peak_bytes;
        } else if constexpr (requires(const MapT& m) { m.bucket_count(); }) {
            bytes = estimate_emhash_bytes(map_);
        }
        return {.ok = true, .digest = last_, .peak_extra_bytes = bytes};
    }

private:
    MapT construct_map() {
        if constexpr (UseTracker) {
            return MapT(0, typename MapT::hasher{}, typename MapT::key_equal{},
                        typename MapT::allocator_type(&counter_));
        } else {
            return MapT{};
        }
    }

    AllocCounter counter_{};
    MapT map_;
    std::vector<std::string> owned_keys_{};
    std::vector<std::string> miss_keys_{};
    std::vector<std::string_view> views_{};
    std::uint64_t expected_ = 0;
    std::uint64_t last_ = 0;
};

std::unique_ptr<benchkit::Kernel> make_lookup_string(std::string_view col,
                                                     std::size_t table_n,
                                                     std::size_t query_n,
                                                     bool hits,
                                                     std::uint64_t seed) {
    using T = MapTraits<std::string, std::uint64_t>;
    switch (parse_impl(col)) {
        case ImplKind::Stria:
            return std::make_unique<LookupStringKernel<T::StriaMap, false, true>>(
                table_n, query_n, hits, seed);
        case ImplKind::UnorderedDense:
            return std::make_unique<LookupStringKernel<T::DenseMap, true, true>>(
                table_n, query_n, hits, seed);
        case ImplKind::Phmap:
            return std::make_unique<LookupStringKernel<T::PhmapMap, true, true>>(
                table_n, query_n, hits, seed);
        case ImplKind::Emhash8:
            return std::make_unique<LookupStringKernel<T::EmhashMap, false, false>>(
                table_n, query_n, hits, seed);
        case ImplKind::StdUnordered:
            return std::make_unique<LookupStringKernel<T::StdMap, true, true>>(
                table_n, query_n, hits, seed);
        default:
            throw std::runtime_error("unsupported column for lookup_string");
    }
}

// -----------------------------------------------------------------------------
// 3. Insert Grow (No Reserve) - u64 & string
// -----------------------------------------------------------------------------
template <typename MapT, typename KeyT, bool UseTracker>
class InsertGrowKernel final : public benchkit::Kernel {
public:
    explicit InsertGrowKernel(std::vector<KeyT> keys) : keys_(std::move(keys)) {
        expected_ = static_cast<std::uint64_t>(keys_.size());
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            counter_.live_bytes = 0;
            counter_.peak_bytes = 0;
            MapT map = construct_map();
            for (std::size_t i = 0; i < keys_.size(); ++i) {
                map.emplace(keys_[i], static_cast<std::uint64_t>(i));
            }
            last_size_ = static_cast<std::uint64_t>(map.size());
            if constexpr (requires(const MapT& m) { m.memory_usage_bytes(); }) {
                last_bytes_ = static_cast<std::int64_t>(map.memory_usage_bytes());
            } else if constexpr (UseTracker) {
                last_bytes_ = counter_.peak_bytes;
            } else if constexpr (requires(const MapT& m) { m.bucket_count(); }) {
                last_bytes_ = estimate_emhash_bytes(map);
            }
            benchkit::do_not_optimize(last_size_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_size_ != expected_) {
            return {.ok = false, .error = "InsertGrow size mismatch"};
        }
        return {.ok = true, .digest = benchkit::mix64(last_size_), .peak_extra_bytes = last_bytes_};
    }

private:
    MapT construct_map() {
        if constexpr (UseTracker) {
            return MapT(0, typename MapT::hasher{}, typename MapT::key_equal{},
                        typename MapT::allocator_type(&counter_));
        } else {
            return MapT{};
        }
    }

    AllocCounter counter_{};
    std::vector<KeyT> keys_;
    std::uint64_t expected_ = 0;
    std::uint64_t last_size_ = 0;
    std::int64_t last_bytes_ = -1;
};

std::unique_ptr<benchkit::Kernel> make_insert_u64(std::string_view col,
                                                  std::size_t n,
                                                  std::uint64_t seed) {
    using T = MapTraits<std::uint64_t, std::uint64_t>;
    auto keys = make_unique_u64_keys(n, seed);
    switch (parse_impl(col)) {
        case ImplKind::Stria:
            return std::make_unique<InsertGrowKernel<T::StriaMap, std::uint64_t, false>>(
                std::move(keys));
        case ImplKind::UnorderedDense:
            return std::make_unique<InsertGrowKernel<T::DenseMap, std::uint64_t, true>>(
                std::move(keys));
        case ImplKind::Phmap:
            return std::make_unique<InsertGrowKernel<T::PhmapMap, std::uint64_t, true>>(
                std::move(keys));
        case ImplKind::Emhash8:
            return std::make_unique<InsertGrowKernel<T::EmhashMap, std::uint64_t, false>>(
                std::move(keys));
        case ImplKind::StdUnordered:
            return std::make_unique<InsertGrowKernel<T::StdMap, std::uint64_t, true>>(
                std::move(keys));
        default:
            throw std::runtime_error("unsupported column for insert_u64");
    }
}

std::unique_ptr<benchkit::Kernel> make_insert_string(std::string_view col,
                                                     std::size_t n,
                                                     std::uint64_t seed) {
    using T = MapTraits<std::string, std::uint64_t>;
    auto keys = make_unique_strings(n, seed);
    switch (parse_impl(col)) {
        case ImplKind::Stria:
            return std::make_unique<InsertGrowKernel<T::StriaMap, std::string, false>>(
                std::move(keys));
        case ImplKind::UnorderedDense:
            return std::make_unique<InsertGrowKernel<T::DenseMap, std::string, true>>(
                std::move(keys));
        case ImplKind::Phmap:
            return std::make_unique<InsertGrowKernel<T::PhmapMap, std::string, true>>(
                std::move(keys));
        case ImplKind::Emhash8:
            return std::make_unique<InsertGrowKernel<T::EmhashMap, std::string, false>>(
                std::move(keys));
        case ImplKind::StdUnordered:
            return std::make_unique<InsertGrowKernel<T::StdMap, std::string, true>>(
                std::move(keys));
        default:
            throw std::runtime_error("unsupported column for insert_string");
    }
}

// -----------------------------------------------------------------------------
// 4. Long-Horizon Erase Churn (10x table capacity) + Post-Churn Miss Probing
// -----------------------------------------------------------------------------
template <typename MapT, bool UseTracker>
class EraseChurnKernel final : public benchkit::Kernel {
public:
    EraseChurnKernel(std::size_t working_set, std::size_t churn_ops, std::uint64_t seed)
        : working_set_(working_set), churn_ops_(churn_ops) {
        init_keys_.resize(working_set);
        for (std::size_t i = 0; i < working_set; ++i) {
            init_keys_[i] = benchkit::mix64(seed + static_cast<std::uint64_t>(i) + 1ULL);
        }
        std::mt19937_64 rng(seed ^ 0x13579BDFULL);
        victim_idx_.resize(churn_ops);
        fresh_keys_.resize(churn_ops);
        for (std::size_t i = 0; i < churn_ops; ++i) {
            victim_idx_[i] = static_cast<std::size_t>(rng() % working_set);
            fresh_keys_[i] = benchkit::mix64(seed + 0x10000000ULL + static_cast<std::uint64_t>(i));
        }
        miss_keys_.resize(working_set);
        for (std::size_t i = 0; i < working_set; ++i) {
            miss_keys_[i] = benchkit::mix64(seed + 0x50000000ULL + static_cast<std::uint64_t>(i));
        }
        expected_ = static_cast<std::uint64_t>(working_set) * 2ULL;
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            counter_.live_bytes = 0;
            counter_.peak_bytes = 0;
            MapT map = construct_map();
            map.reserve(working_set_);
            std::vector<std::uint64_t> live = init_keys_;
            for (std::uint64_t k : live) {
                map.emplace(k, k);
            }

            for (std::size_t i = 0; i < churn_ops_; ++i) {
                const std::size_t idx = victim_idx_[i];
                map.erase(live[idx]);
                const std::uint64_t fresh = fresh_keys_[i];
                map.emplace(fresh, fresh);
                live[idx] = fresh;
            }

            std::uint64_t misses = 0;
            for (std::uint64_t mk : miss_keys_) {
                if (map.find(mk) == map.end()) {
                    ++misses;
                }
            }

            last_digest_ = static_cast<std::uint64_t>(map.size()) + misses;
            if constexpr (requires(const MapT& m) { m.memory_usage_bytes(); }) {
                last_bytes_ = static_cast<std::int64_t>(map.memory_usage_bytes());
            } else if constexpr (UseTracker) {
                last_bytes_ = counter_.peak_bytes;
            } else if constexpr (requires(const MapT& m) { m.bucket_count(); }) {
                last_bytes_ = estimate_emhash_bytes(map);
            }
            benchkit::do_not_optimize(last_digest_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_digest_ != expected_) {
            return {.ok = false, .error = "EraseChurn digest mismatch"};
        }
        return {.ok = true, .digest = benchkit::mix64(last_digest_), .peak_extra_bytes = last_bytes_};
    }

private:
    MapT construct_map() {
        if constexpr (UseTracker) {
            return MapT(0, typename MapT::hasher{}, typename MapT::key_equal{},
                        typename MapT::allocator_type(&counter_));
        } else {
            return MapT{};
        }
    }

    AllocCounter counter_{};
    std::size_t working_set_;
    std::size_t churn_ops_;
    std::vector<std::uint64_t> init_keys_{};
    std::vector<std::size_t> victim_idx_{};
    std::vector<std::uint64_t> fresh_keys_{};
    std::vector<std::uint64_t> miss_keys_{};
    std::uint64_t expected_ = 0;
    std::uint64_t last_digest_ = 0;
    std::int64_t last_bytes_ = -1;
};

std::unique_ptr<benchkit::Kernel> make_erase_churn(std::string_view col,
                                                   std::size_t working_set,
                                                   std::size_t churn_ops,
                                                   std::uint64_t seed) {
    using T = MapTraits<std::uint64_t, std::uint64_t>;
    switch (parse_impl(col)) {
        case ImplKind::Stria:
            return std::make_unique<EraseChurnKernel<T::StriaMap, false>>(
                working_set, churn_ops, seed);
        case ImplKind::UnorderedDense:
            return std::make_unique<EraseChurnKernel<T::DenseMap, true>>(
                working_set, churn_ops, seed);
        case ImplKind::Phmap:
            return std::make_unique<EraseChurnKernel<T::PhmapMap, true>>(
                working_set, churn_ops, seed);
        case ImplKind::Emhash8:
            return std::make_unique<EraseChurnKernel<T::EmhashMap, false>>(
                working_set, churn_ops, seed);
        case ImplKind::StdUnordered:
            return std::make_unique<EraseChurnKernel<T::StdMap, true>>(
                working_set, churn_ops, seed);
        default:
            throw std::runtime_error("unsupported column for erase_churn");
    }
}

// -----------------------------------------------------------------------------
// 5. Adversarial Stride Keys (k << 16)
// -----------------------------------------------------------------------------
template <typename MapT, bool UseTracker>
class AdversarialKeysKernel final : public benchkit::Kernel {
public:
    AdversarialKeysKernel(std::size_t n, std::uint64_t seed) : keys_(n) {
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i < n; ++i) {
            keys_[i] = (static_cast<std::uint64_t>(i) + seed) << 16U;
            sum += static_cast<std::uint64_t>(i);
        }
        expected_ = sum;
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            counter_.live_bytes = 0;
            counter_.peak_bytes = 0;
            MapT map = construct_map();
            map.reserve(keys_.size());
            for (std::size_t i = 0; i < keys_.size(); ++i) {
                map.emplace(keys_[i], static_cast<std::uint64_t>(i));
            }
            std::uint64_t sum = 0;
            for (std::uint64_t k : keys_) {
                auto it = map.find(k);
                if (it != map.end()) {
                    sum += it->second;
                }
            }
            last_sum_ = sum;
            if constexpr (requires(const MapT& m) { m.memory_usage_bytes(); }) {
                last_bytes_ = static_cast<std::int64_t>(map.memory_usage_bytes());
            } else if constexpr (UseTracker) {
                last_bytes_ = counter_.peak_bytes;
            } else if constexpr (requires(const MapT& m) { m.bucket_count(); }) {
                last_bytes_ = estimate_emhash_bytes(map);
            }
            benchkit::do_not_optimize(last_sum_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_sum_ != expected_) {
            return {.ok = false, .error = "AdversarialKeys sum mismatch"};
        }
        return {.ok = true, .digest = last_sum_, .peak_extra_bytes = last_bytes_};
    }

private:
    MapT construct_map() {
        if constexpr (UseTracker) {
            return MapT(0, typename MapT::hasher{}, typename MapT::key_equal{},
                        typename MapT::allocator_type(&counter_));
        } else {
            return MapT{};
        }
    }

    AllocCounter counter_{};
    std::vector<std::uint64_t> keys_;
    std::uint64_t expected_ = 0;
    std::uint64_t last_sum_ = 0;
    std::int64_t last_bytes_ = -1;
};

std::unique_ptr<benchkit::Kernel> make_adversarial(std::string_view col,
                                                   std::size_t n,
                                                   std::uint64_t seed) {
    using T = MapTraits<std::uint64_t, std::uint64_t>;
    switch (parse_impl(col)) {
        case ImplKind::Stria:
            return std::make_unique<AdversarialKeysKernel<T::StriaMap, false>>(n, seed);
        case ImplKind::UnorderedDense:
            return std::make_unique<AdversarialKeysKernel<T::DenseMap, true>>(n, seed);
        case ImplKind::Phmap:
            return std::make_unique<AdversarialKeysKernel<T::PhmapMap, true>>(n, seed);
        case ImplKind::Emhash8:
            return std::make_unique<AdversarialKeysKernel<T::EmhashMap, false>>(n, seed);
        case ImplKind::StdUnordered:
            return std::make_unique<AdversarialKeysKernel<T::StdMap, true>>(n, seed);
        default:
            throw std::runtime_error("unsupported column for adversarial_keys");
    }
}

// -----------------------------------------------------------------------------
// 6. Full Sequential Iteration (256K)
// -----------------------------------------------------------------------------
template <typename MapT, bool UseTracker, bool UseForEach>
class IterateFullKernel final : public benchkit::Kernel {
public:
    IterateFullKernel(std::size_t n, std::uint64_t seed) : map_(construct_map()) {
        auto keys = make_unique_u64_keys(n, seed);
        map_.reserve(n);
        std::uint64_t expected = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t v = keys[i] ^ 0x5555555555555555ULL;
            map_.emplace(keys[i], v);
            expected += keys[i] ^ v;
        }
        expected_ = expected;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t acc = 0;
        for (std::size_t b = 0; b < batch; ++b) {
            acc = 0;
            if constexpr (UseForEach) {
                map_.for_each([&](std::uint64_t k, std::uint64_t v) noexcept { acc += k ^ v; });
            } else {
                for (const auto entry : map_) {
                    acc += entry.first ^ entry.second;
                }
            }
            benchkit::do_not_optimize(acc);
        }
        last_ = acc;
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) {
            return {.ok = false, .error = "IterateFull sum mismatch"};
        }
        std::int64_t bytes = -1;
        if constexpr (requires(const MapT& m) { m.memory_usage_bytes(); }) {
            bytes = static_cast<std::int64_t>(map_.memory_usage_bytes());
        } else if constexpr (UseTracker) {
            bytes = counter_.peak_bytes;
        } else if constexpr (requires(const MapT& m) { m.bucket_count(); }) {
            bytes = estimate_emhash_bytes(map_);
        }
        return {.ok = true, .digest = last_, .peak_extra_bytes = bytes};
    }

private:
    MapT construct_map() {
        if constexpr (UseTracker) {
            return MapT(0, typename MapT::hasher{}, typename MapT::key_equal{},
                        typename MapT::allocator_type(&counter_));
        } else {
            return MapT{};
        }
    }

    AllocCounter counter_{};
    MapT map_;
    std::uint64_t expected_ = 0;
    std::uint64_t last_ = 0;
};

std::unique_ptr<benchkit::Kernel> make_iterate_full(std::string_view col,
                                                    std::size_t n,
                                                    std::uint64_t seed) {
    using T = MapTraits<std::uint64_t, std::uint64_t>;
    switch (parse_impl(col)) {
        case ImplKind::Stria:
            return std::make_unique<IterateFullKernel<T::StriaMap, false, true>>(n, seed);
        case ImplKind::UnorderedDense:
            return std::make_unique<IterateFullKernel<T::DenseMap, true, false>>(n, seed);
        case ImplKind::Phmap:
            return std::make_unique<IterateFullKernel<T::PhmapMap, true, false>>(n, seed);
        case ImplKind::Emhash8:
            return std::make_unique<IterateFullKernel<T::EmhashMap, false, false>>(n, seed);
        case ImplKind::StdUnordered:
            return std::make_unique<IterateFullKernel<T::StdMap, true, false>>(n, seed);
        default:
            throw std::runtime_error("unsupported column for iterate_full");
    }
}

// -----------------------------------------------------------------------------
// 7. Out-of-L3 DRAM Batch Lookup (4M entries, 256K distinct mixed queries)
//    Measures single-pass find_batch_each on stria vs single-pass scalar lookup on peers.
// -----------------------------------------------------------------------------
template <typename MapT, bool UseTracker, bool UseFindBatchEach>
class BatchLookupKernel final : public benchkit::Kernel {
public:
    BatchLookupKernel(std::size_t table_n, std::size_t query_n, std::uint64_t seed)
        : map_(construct_map()) {
        auto keys = make_unique_u64_keys(table_n, seed);
        map_.reserve(table_n);
        for (std::size_t i = 0; i < table_n; ++i) {
            map_.emplace(keys[i], keys[i] * 3ULL + 1ULL);
        }

        queries_.resize(query_n);
        std::mt19937_64 rng(seed ^ 0xF00DCAFEULL);
        for (std::size_t i = 0; i < query_n; ++i) {
            if ((i & 1U) == 0U) {
                queries_[i] = keys[static_cast<std::size_t>(rng() % table_n)];
            } else {
                queries_[i] = benchkit::mix64(seed + 0x88888888ULL + static_cast<std::uint64_t>(i));
            }
        }

        std::uint64_t acc = 0;
        for (std::uint64_t q : queries_) {
            auto it = map_.find(q);
            if (it != map_.end()) acc += it->second;
            else acc ^= 0x77777777ULL;
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t acc = 0;
        for (std::size_t b = 0; b < batch; ++b) {
            acc = 0;
            if constexpr (UseFindBatchEach) {
                const auto& cmap = map_;
                cmap.find_batch_each(
                    std::span<const std::uint64_t>{queries_},
                    [&](std::size_t, const std::uint64_t&, const std::uint64_t& v) noexcept {
                        acc += v;
                    },
                    [&](std::size_t) noexcept { acc ^= 0x77777777ULL; });
            } else {
                for (std::uint64_t q : queries_) {
                    auto it = map_.find(q);
                    if (it != map_.end()) acc += it->second;
                    else acc ^= 0x77777777ULL;
                }
            }
            benchkit::do_not_optimize(acc);
        }
        last_ = acc;
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) {
            return {.ok = false, .error = "BatchLookup digest mismatch"};
        }
        std::int64_t bytes = -1;
        if constexpr (requires(const MapT& m) { m.memory_usage_bytes(); }) {
            bytes = static_cast<std::int64_t>(map_.memory_usage_bytes());
        } else if constexpr (UseTracker) {
            bytes = counter_.peak_bytes;
        } else if constexpr (requires(const MapT& m) { m.bucket_count(); }) {
            bytes = estimate_emhash_bytes(map_);
        }
        return {.ok = true, .digest = last_, .peak_extra_bytes = bytes};
    }

private:
    MapT construct_map() {
        if constexpr (UseTracker) {
            return MapT(0, typename MapT::hasher{}, typename MapT::key_equal{},
                        typename MapT::allocator_type(&counter_));
        } else {
            return MapT{};
        }
    }

    AllocCounter counter_{};
    MapT map_;
    std::vector<std::uint64_t> queries_{};
    std::uint64_t expected_ = 0;
    std::uint64_t last_ = 0;
};

std::unique_ptr<benchkit::Kernel> make_batch_lookup(std::string_view col,
                                                    std::size_t table_n,
                                                    std::size_t query_n,
                                                    std::uint64_t seed) {
    using T = MapTraits<std::uint64_t, std::uint64_t>;
    switch (parse_impl(col)) {
        case ImplKind::Stria:
            return std::make_unique<BatchLookupKernel<T::StriaMap, false, true>>(
                table_n, query_n, seed);
        case ImplKind::UnorderedDense:
            return std::make_unique<BatchLookupKernel<T::DenseMap, true, false>>(
                table_n, query_n, seed);
        case ImplKind::Phmap:
            return std::make_unique<BatchLookupKernel<T::PhmapMap, true, false>>(
                table_n, query_n, seed);
        case ImplKind::Emhash8:
            return std::make_unique<BatchLookupKernel<T::EmhashMap, false, false>>(
                table_n, query_n, seed);
        case ImplKind::StdUnordered:
            return std::make_unique<BatchLookupKernel<T::StdMap, true, false>>(
                table_n, query_n, seed);
        default:
            throw std::runtime_error("unsupported column for batch_lookup");
    }
}

// -----------------------------------------------------------------------------
// 8. Ordered Small Dict Lifecycle (12 keys: build + lookup + overwrite + iterate)
// -----------------------------------------------------------------------------
class OrderedSmallKernel final : public benchkit::Kernel {
public:
    OrderedSmallKernel(ImplKind kind, std::uint64_t seed)
        : kind_(kind), arena_(64U * 1024U) {
        keys_ = make_unique_u64_keys(12U, seed);
        // Compute order-independent expected digest (sum of final k ^ v + lookup sums).
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < 12U; ++i) {
            acc += keys_[i] + 1ULL;                 // initial lookup
            acc += keys_[i] ^ (keys_[i] + 100ULL);  // final iterate after overwrite
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t acc = 0;
        bool order_ok = true;
        for (std::size_t b = 0; b < batch; ++b) {
            acc = 0;
            order_ok = true;
            if (kind_ == ImplKind::Stria) {
                stria::ordered_map<std::uint64_t, std::uint64_t> m;
                for (std::size_t i = 0; i < 12U; ++i) m.emplace(keys_[i], keys_[i] + 1ULL);
                for (std::size_t i = 0; i < 12U; ++i) {
                    const std::int32_t ix = m.find_index(keys_[i]);
                    if (ix >= 0) acc += m.value_at_index(ix);
                }
                for (std::size_t i = 0; i < 12U; ++i) {
                    m.insert_or_assign(keys_[i], keys_[i] + 100ULL);
                }
                std::size_t pos = 0;
                m.for_each([&](std::uint64_t k, std::uint64_t v) noexcept {
                    if (pos >= 12U || k != keys_[pos]) order_ok = false;
                    ++pos;
                    acc += k ^ v;
                });
                last_bytes_ = static_cast<std::int64_t>(m.memory_usage_bytes());
            } else if (kind_ == ImplKind::StriaArena) {
                arena_.reset();
                using ArenaMap = MapTraits<std::uint64_t, std::uint64_t>::StriaOrderedArena;
                ArenaMap m(0U, stria::Hash<std::uint64_t>{}, std::equal_to<>{},
                           BenchArenaAllocator(&arena_));
                for (std::size_t i = 0; i < 12U; ++i) m.emplace(keys_[i], keys_[i] + 1ULL);
                for (std::size_t i = 0; i < 12U; ++i) {
                    const std::int32_t ix = m.find_index(keys_[i]);
                    if (ix >= 0) acc += m.value_at_index(ix);
                }
                for (std::size_t i = 0; i < 12U; ++i) {
                    m.insert_or_assign(keys_[i], keys_[i] + 100ULL);
                }
                std::size_t pos = 0;
                m.for_each([&](std::uint64_t k, std::uint64_t v) noexcept {
                    if (pos >= 12U || k != keys_[pos]) order_ok = false;
                    ++pos;
                    acc += k ^ v;
                });
                last_bytes_ = static_cast<std::int64_t>(arena_.offset);
            } else if (kind_ == ImplKind::CPythonDict) {
                CPythonCompactDict m;
                for (std::size_t i = 0; i < 12U; ++i) m.emplace(keys_[i], keys_[i] + 1ULL);
                for (std::size_t i = 0; i < 12U; ++i) {
                    if (const auto* e = m.find_entry(keys_[i])) acc += e->second;
                }
                for (std::size_t i = 0; i < 12U; ++i) {
                    m.insert_or_assign(keys_[i], keys_[i] + 100ULL);
                }
                std::size_t pos = 0;
                m.for_each([&](std::uint64_t k, std::uint64_t v) noexcept {
                    if (pos >= 12U || k != keys_[pos]) order_ok = false;
                    ++pos;
                    acc += k ^ v;
                });
                last_bytes_ = m.memory_usage_bytes();
            } else {
                counter_.live_bytes = 0;
                counter_.peak_bytes = 0;
                MapTraits<std::uint64_t, std::uint64_t>::StdMap m(
                    0, std::hash<std::uint64_t>{}, std::equal_to<std::uint64_t>{},
                    TrackingAllocator<std::pair<const std::uint64_t, std::uint64_t>>(&counter_));
                for (std::size_t i = 0; i < 12U; ++i) m.emplace(keys_[i], keys_[i] + 1ULL);
                for (std::size_t i = 0; i < 12U; ++i) {
                    auto it = m.find(keys_[i]);
                    if (it != m.end()) acc += it->second;
                }
                for (std::size_t i = 0; i < 12U; ++i) {
                    m.insert_or_assign(keys_[i], keys_[i] + 100ULL);
                }
                for (const auto& [k, v] : m) {
                    acc += k ^ v;
                }
                last_bytes_ = counter_.peak_bytes;
            }
            benchkit::do_not_optimize(acc);
        }
        last_ = acc;
        order_ok_ = order_ok;
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (!order_ok_) {
            return {.ok = false, .error = "OrderedSmall insertion order mismatch"};
        }
        if (last_ != expected_) {
            return {.ok = false, .error = "OrderedSmall digest mismatch"};
        }
        return {.ok = true, .digest = last_, .peak_extra_bytes = last_bytes_};
    }

private:
    ImplKind kind_;
    BenchBumpArena arena_;
    AllocCounter counter_{};
    std::vector<std::uint64_t> keys_{};
    std::uint64_t expected_ = 0;
    std::uint64_t last_ = 0;
    bool order_ok_ = true;
    std::int64_t last_bytes_ = -1;
};

// -----------------------------------------------------------------------------
// 9. Ordered JIT Inline-Cache Hit (64 keys, 4096 hits)
//    stria: version_tag + entry_idx IC guard vs full hash lookup on peers.
// -----------------------------------------------------------------------------
class OrderedJitIcKernel final : public benchkit::Kernel {
public:
    OrderedJitIcKernel(ImplKind kind, std::size_t table_n, std::size_t query_n, std::uint64_t seed)
        : kind_(kind),
          std_map_(0, std::hash<std::uint64_t>{}, std::equal_to<std::uint64_t>{},
                   TrackingAllocator<std::pair<const std::uint64_t, std::uint64_t>>(&counter_)) {
        auto keys = make_unique_u64_keys(table_n, seed);
        stria_map_.reserve(table_n);
        cpy_map_.reserve(table_n);
        std_map_.reserve(table_n);
        for (std::size_t i = 0; i < table_n; ++i) {
            const std::uint64_t val = keys[i] ^ 0x123456789ABCDEF0ULL;
            stria_map_.emplace(keys[i], val);
            cpy_map_.emplace(keys[i], val);
            std_map_.emplace(keys[i], val);
        }

        // 8 monomorphic/polymorphic call-site inline cache slots cycling through queries.
        std::mt19937_64 rng(seed ^ 0x4242ULL);
        queries_.resize(query_n);
        ic_sites_.resize(query_n);
        const std::uint64_t ver = stria_map_.version_tag();
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < query_n; ++i) {
            const std::uint64_t k = keys[static_cast<std::size_t>(rng() % table_n)];
            queries_[i] = k;
            const std::int32_t ix = stria_map_.find_index(k);
            ic_sites_[i] = IcSlot{ver, ix};
            acc += stria_map_.value_at_index(ix);
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t acc = 0;
        for (std::size_t b = 0; b < batch; ++b) {
            acc = 0;
            if (kind_ == ImplKind::Stria) {
                for (std::size_t i = 0; i < queries_.size(); ++i) {
                    IcSlot& ic = ic_sites_[i];
                    if (stria_map_.version_tag() == ic.version) [[likely]] {
                        acc += stria_map_.value_at_index(ic.entry_idx);
                    } else {
                        const std::int32_t ix = stria_map_.find_index(queries_[i]);
                        ic.version = stria_map_.version_tag();
                        ic.entry_idx = ix;
                        if (ix >= 0) acc += stria_map_.value_at_index(ix);
                    }
                }
            } else if (kind_ == ImplKind::CPythonDict) {
                for (std::uint64_t q : queries_) {
                    if (const auto* e = cpy_map_.find_entry(q)) acc += e->second;
                }
            } else {
                for (std::uint64_t q : queries_) {
                    auto it = std_map_.find(q);
                    if (it != std_map_.end()) acc += it->second;
                }
            }
            benchkit::do_not_optimize(acc);
        }
        last_ = acc;
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) {
            return {.ok = false, .error = "OrderedJitIc digest mismatch"};
        }
        std::int64_t bytes = -1;
        if (kind_ == ImplKind::Stria) {
            bytes = static_cast<std::int64_t>(stria_map_.memory_usage_bytes());
        } else if (kind_ == ImplKind::CPythonDict) {
            bytes = cpy_map_.memory_usage_bytes();
        } else {
            bytes = counter_.peak_bytes;
        }
        return {.ok = true, .digest = last_, .peak_extra_bytes = bytes};
    }

private:
    struct IcSlot {
        std::uint64_t version = 0;
        std::int32_t entry_idx = -1;
    };

    ImplKind kind_;
    AllocCounter counter_{};
    stria::ordered_map<std::uint64_t, std::uint64_t> stria_map_{};
    CPythonCompactDict cpy_map_{};
    MapTraits<std::uint64_t, std::uint64_t>::StdMap std_map_;
    std::vector<std::uint64_t> queries_{};
    std::vector<IcSlot> ic_sites_{};
    std::uint64_t expected_ = 0;
    std::uint64_t last_ = 0;
};

// -----------------------------------------------------------------------------
// 10. Ordered 10x Churn + Exact Insertion-Order Verification + Post-Churn Misses
// -----------------------------------------------------------------------------
class OrderedChurnKernel final : public benchkit::Kernel {
public:
    OrderedChurnKernel(ImplKind kind,
                       std::size_t working_set,
                       std::size_t churn_ops,
                       std::uint64_t seed)
        : kind_(kind), working_set_(working_set), churn_ops_(churn_ops) {
        init_keys_.resize(working_set);
        for (std::size_t i = 0; i < working_set; ++i) {
            init_keys_[i] = benchkit::mix64(seed + static_cast<std::uint64_t>(i) + 1ULL);
        }
        std::mt19937_64 rng(seed ^ 0x2468ACE0ULL);
        victim_idx_.resize(churn_ops);
        fresh_keys_.resize(churn_ops);
        for (std::size_t i = 0; i < churn_ops; ++i) {
            victim_idx_[i] = static_cast<std::size_t>(rng() % working_set);
            fresh_keys_[i] = benchkit::mix64(seed + 0x20000000ULL + static_cast<std::uint64_t>(i));
        }
        miss_keys_.resize(working_set);
        for (std::size_t i = 0; i < working_set; ++i) {
            miss_keys_[i] = benchkit::mix64(seed + 0x60000000ULL + static_cast<std::uint64_t>(i));
        }

        // Precompute exact expected final insertion order using timestamp simulation.
        std::vector<std::pair<std::size_t, std::uint64_t>> live_ts(working_set);
        for (std::size_t i = 0; i < working_set; ++i) {
            live_ts[i] = {i, init_keys_[i]};
        }
        for (std::size_t i = 0; i < churn_ops; ++i) {
            live_ts[victim_idx_[i]] = {working_set + i, fresh_keys_[i]};
        }
        std::sort(live_ts.begin(), live_ts.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        std::uint64_t ord_hash = 0xcbf29ce484222325ULL;
        for (const auto& [ts, k] : live_ts) {
            ord_hash = benchkit::mix64(ord_hash ^ k);
        }
        expected_order_hash_ = ord_hash;
        expected_ = static_cast<std::uint64_t>(working_set) * 2ULL;
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            counter_.live_bytes = 0;
            counter_.peak_bytes = 0;
            std::vector<std::uint64_t> live = init_keys_;
            std::uint64_t misses = 0;
            std::size_t final_size = 0;
            order_ok_ = true;

            if (kind_ == ImplKind::Stria) {
                stria::ordered_map<std::uint64_t, std::uint64_t> map;
                map.reserve(working_set_);
                for (std::uint64_t k : live) map.emplace(k, k);
                for (std::size_t i = 0; i < churn_ops_; ++i) {
                    const std::size_t idx = victim_idx_[i];
                    map.erase(live[idx]);
                    const std::uint64_t fresh = fresh_keys_[i];
                    map.emplace(fresh, fresh);
                    live[idx] = fresh;
                }
                for (std::uint64_t mk : miss_keys_) {
                    if (map.find_index(mk) < 0) ++misses;
                }
                std::uint64_t ord_hash = 0xcbf29ce484222325ULL;
                map.for_each([&](std::uint64_t k, std::uint64_t) noexcept {
                    ord_hash = benchkit::mix64(ord_hash ^ k);
                });
                order_ok_ = (ord_hash == expected_order_hash_);
                final_size = map.size();
                last_bytes_ = static_cast<std::int64_t>(map.memory_usage_bytes());
            } else if (kind_ == ImplKind::CPythonDict) {
                CPythonCompactDict map;
                map.reserve(working_set_);
                for (std::uint64_t k : live) map.emplace(k, k);
                for (std::size_t i = 0; i < churn_ops_; ++i) {
                    const std::size_t idx = victim_idx_[i];
                    map.erase(live[idx]);
                    const std::uint64_t fresh = fresh_keys_[i];
                    map.emplace(fresh, fresh);
                    live[idx] = fresh;
                }
                for (std::uint64_t mk : miss_keys_) {
                    if (map.find_entry(mk) == nullptr) ++misses;
                }
                std::uint64_t ord_hash = 0xcbf29ce484222325ULL;
                map.for_each([&](std::uint64_t k, std::uint64_t) noexcept {
                    ord_hash = benchkit::mix64(ord_hash ^ k);
                });
                order_ok_ = (ord_hash == expected_order_hash_);
                final_size = map.size();
                last_bytes_ = map.memory_usage_bytes();
            } else {
                MapTraits<std::uint64_t, std::uint64_t>::StdMap map(
                    0, std::hash<std::uint64_t>{}, std::equal_to<std::uint64_t>{},
                    TrackingAllocator<std::pair<const std::uint64_t, std::uint64_t>>(&counter_));
                map.reserve(working_set_);
                for (std::uint64_t k : live) map.emplace(k, k);
                for (std::size_t i = 0; i < churn_ops_; ++i) {
                    const std::size_t idx = victim_idx_[i];
                    map.erase(live[idx]);
                    const std::uint64_t fresh = fresh_keys_[i];
                    map.emplace(fresh, fresh);
                    live[idx] = fresh;
                }
                for (std::uint64_t mk : miss_keys_) {
                    if (map.find(mk) == map.end()) ++misses;
                }
                final_size = map.size();
                last_bytes_ = counter_.peak_bytes;
            }
            last_digest_ = static_cast<std::uint64_t>(final_size) + misses;
            benchkit::do_not_optimize(last_digest_);
        }
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (!order_ok_) {
            return {.ok = false, .error = "OrderedChurn exact insertion order mismatch"};
        }
        if (last_digest_ != expected_) {
            return {.ok = false, .error = "OrderedChurn digest mismatch"};
        }
        return {.ok = true, .digest = benchkit::mix64(last_digest_), .peak_extra_bytes = last_bytes_};
    }

private:
    ImplKind kind_;
    AllocCounter counter_{};
    std::size_t working_set_;
    std::size_t churn_ops_;
    std::vector<std::uint64_t> init_keys_{};
    std::vector<std::size_t> victim_idx_{};
    std::vector<std::uint64_t> fresh_keys_{};
    std::vector<std::uint64_t> miss_keys_{};
    std::uint64_t expected_order_hash_ = 0;
    std::uint64_t expected_ = 0;
    std::uint64_t last_digest_ = 0;
    bool order_ok_ = true;
    std::int64_t last_bytes_ = -1;
};

// -----------------------------------------------------------------------------
// 11. Ordered Dense Iteration (256K): stria::ordered_map vs unordered_dense, phmap, CPython, std
// -----------------------------------------------------------------------------
std::unique_ptr<benchkit::Kernel> make_ordered_iterate(std::string_view col,
                                                       std::size_t n,
                                                       std::uint64_t seed) {
    using T = MapTraits<std::uint64_t, std::uint64_t>;
    switch (parse_impl(col)) {
        case ImplKind::Stria:
            return std::make_unique<IterateFullKernel<T::StriaOrdered, false, true>>(n, seed);
        case ImplKind::UnorderedDense:
            return std::make_unique<IterateFullKernel<T::DenseMap, true, false>>(n, seed);
        case ImplKind::Phmap:
            return std::make_unique<IterateFullKernel<T::PhmapMap, true, false>>(n, seed);
        case ImplKind::CPythonDict:
            return std::make_unique<IterateFullKernel<CPythonCompactDict, false, true>>(n, seed);
        case ImplKind::StdUnordered:
            return std::make_unique<IterateFullKernel<T::StdMap, true, false>>(n, seed);
        default:
            throw std::runtime_error("unsupported column for ordered_iterate");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> FLAT_COLS = {
        "stria/serial",
        "unordered-dense/serial",
        "phmap/serial",
        "emhash8/serial",
        "std-unordered/serial",
    };
    const std::vector<std::string> ORDERED_SMALL_COLS = {
        "stria/serial",
        "stria-arena/serial",
        "cpython-dict/serial",
        "std-unordered/serial",
    };
    const std::vector<std::string> ORDERED_IC_COLS = {
        "stria/serial",
        "cpython-dict/serial",
        "std-unordered/serial",
    };
    const std::vector<std::string> ORDERED_ITER_COLS = {
        "stria/serial",
        "unordered-dense/serial",
        "phmap/serial",
        "cpython-dict/serial",
        "std-unordered/serial",
    };

    benchkit::Registry reg;
    reg.set_flags("release-ipo");

    // 1. lookup_hit
    reg.add_case({
        .id = "lookup_hit/u64_l2/8192@serial",
        .operation = "lookup_hit",
        .axes = {{"workload", "u64_l2"}, {"length", "8192"}},
        .work_units = 8192U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 8192U, 8192U, true, false, seed);
        },
    });
    reg.add_case({
        .id = "lookup_hit/u64_highload/800000@serial",
        .operation = "lookup_hit",
        .axes = {{"workload", "u64_highload"}, {"length", "800000"}},
        .work_units = 32768U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 800000U, 32768U, true, false, seed);
        },
    });
    reg.add_case({
        .id = "lookup_hit/u64_dram/4194304@serial",
        .operation = "lookup_hit",
        .axes = {{"workload", "u64_dram"}, {"length", "4194304"}},
        .work_units = 262144U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 4194304U, 262144U, true, false, seed);
        },
    });
    reg.add_case({
        .id = "lookup_hit/string_view/65536@serial",
        .operation = "lookup_hit",
        .axes = {{"workload", "string_view"}, {"length", "65536"}},
        .work_units = 16384U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_string(col, 65536U, 16384U, true, seed);
        },
    });
    reg.add_case({
        .id = "lookup_hit/zipf_u64/65536@serial",
        .operation = "lookup_hit",
        .axes = {{"workload", "zipf_u64"}, {"length", "65536"}},
        .work_units = 16384U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 65536U, 16384U, true, true, seed);
        },
    });

    // 2. lookup_miss
    reg.add_case({
        .id = "lookup_miss/u64_l2/8192@serial",
        .operation = "lookup_miss",
        .axes = {{"workload", "u64_l2"}, {"length", "8192"}},
        .work_units = 8192U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 8192U, 8192U, false, false, seed);
        },
    });
    reg.add_case({
        .id = "lookup_miss/u64_highload/800000@serial",
        .operation = "lookup_miss",
        .axes = {{"workload", "u64_highload"}, {"length", "800000"}},
        .work_units = 32768U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 800000U, 32768U, false, false, seed);
        },
    });
    reg.add_case({
        .id = "lookup_miss/u64_dram/4194304@serial",
        .operation = "lookup_miss",
        .axes = {{"workload", "u64_dram"}, {"length", "4194304"}},
        .work_units = 262144U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 4194304U, 262144U, false, false, seed);
        },
    });
    reg.add_case({
        .id = "lookup_miss/string_view/65536@serial",
        .operation = "lookup_miss",
        .axes = {{"workload", "string_view"}, {"length", "65536"}},
        .work_units = 16384U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_string(col, 65536U, 16384U, false, seed);
        },
    });

    // 3. insert_grow
    reg.add_case({
        .id = "insert_grow/u64/262144@serial",
        .operation = "insert_grow",
        .axes = {{"workload", "u64"}, {"length", "262144"}},
        .work_units = 262144U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_insert_u64(col, 262144U, seed);
        },
    });
    reg.add_case({
        .id = "insert_grow/string/65536@serial",
        .operation = "insert_grow",
        .axes = {{"workload", "string"}, {"length", "65536"}},
        .work_units = 65536U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_insert_string(col, 65536U, seed);
        },
    });

    // 4. erase_churn
    reg.add_case({
        .id = "erase_churn/u64_10x/32768@serial",
        .operation = "erase_churn",
        .axes = {{"workload", "u64_10x"}, {"length", "32768"}},
        .work_units = 327680U + 32768U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_erase_churn(col, 32768U, 327680U, seed);
        },
    });

    // 5. adversarial_keys
    reg.add_case({
        .id = "adversarial_keys/stride16_u64/16384@serial",
        .operation = "adversarial_keys",
        .axes = {{"workload", "stride16_u64"}, {"length", "16384"}},
        .work_units = 16384U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_adversarial(col, 16384U, seed);
        },
    });

    // 6. iterate_full
    reg.add_case({
        .id = "iterate_full/u64/262144@serial",
        .operation = "iterate_full",
        .axes = {{"workload", "u64"}, {"length", "262144"}},
        .work_units = 262144U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_iterate_full(col, 262144U, seed);
        },
    });

    // 7. batch_lookup (genuinely DRAM-exceeding 4M table, 256K mixed queries)
    reg.add_case({
        .id = "batch_lookup/u64_dram/4194304@serial",
        .operation = "batch_lookup",
        .axes = {{"workload", "u64_dram"}, {"length", "4194304"}},
        .work_units = 262144U,
        .unit = "items",
        .columns = FLAT_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_batch_lookup(col, 4194304U, 262144U, seed);
        },
    });

    // 8. ordered_small (12-key local dict lifecycle)
    reg.add_case({
        .id = "ordered_small/local_12@serial",
        .operation = "ordered_small",
        .axes = {{"workload", "local_12"}, {"length", "12"}},
        .work_units = 12U,
        .unit = "items",
        .columns = ORDERED_SMALL_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<OrderedSmallKernel>(parse_impl(col), seed);
        },
    });

    // 9. ordered_jit_ic (version_tag + entry_idx inline-cache hit)
    reg.add_case({
        .id = "ordered_jit_ic/hit_64@serial",
        .operation = "ordered_jit_ic",
        .axes = {{"workload", "hit_64"}, {"length", "64"}},
        .work_units = 4096U,
        .unit = "items",
        .columns = ORDERED_IC_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<OrderedJitIcKernel>(parse_impl(col), 64U, 4096U, seed);
        },
    });

    // 10. ordered_churn (10x churn + exact insertion order verification + misses)
    reg.add_case({
        .id = "ordered_churn/u64_10x/32768@serial",
        .operation = "ordered_churn",
        .axes = {{"workload", "u64_10x"}, {"length", "32768"}},
        .work_units = 327680U + 32768U,
        .unit = "items",
        .columns = ORDERED_IC_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return std::make_unique<OrderedChurnKernel>(parse_impl(col), 32768U, 327680U, seed);
        },
    });

    // 11. ordered_iterate (dense insertion-ordered iteration 256K)
    reg.add_case({
        .id = "ordered_iterate/u64/262144@serial",
        .operation = "ordered_iterate",
        .axes = {{"workload", "u64"}, {"length", "262144"}},
        .work_units = 262144U,
        .unit = "items",
        .columns = ORDERED_ITER_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_ordered_iterate(col, 262144U, seed);
        },
    });

    return reg.run_cli(argc, argv);
}
