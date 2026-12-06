// SPDX-License-Identifier: BSD-2-Clause

#include "benchkit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <ankerl/unordered_dense.h>
#include <emhash/hash_table8.hpp>
#include <parallel_hashmap/phmap.h>

#include <vectab/vectab.hpp>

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

struct TransparentStringHash {
    using is_transparent = void;
    using is_avalanching = void;

    std::size_t operator()(std::string_view sv) const noexcept {
        return static_cast<std::size_t>(vectab::hash_bytes(sv.data(), sv.size()));
    }
    std::size_t operator()(const std::string& s) const noexcept {
        return static_cast<std::size_t>(vectab::hash_bytes(s.data(), s.size()));
    }
};

enum class ImplKind {
    Vectab,
    UnorderedDense,
    Phmap,
    Emhash8,
    StdUnordered,
};

ImplKind parse_impl(std::string_view col) {
    if (col.starts_with("vectab/")) return ImplKind::Vectab;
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
    using VectabMap = vectab::flat_map<std::uint64_t, std::uint64_t>;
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
    using VectabMap = vectab::flat_map<std::string, std::uint64_t>;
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
    // emhash8 allocates bucket_count() slots + bucket_count() index entries.
    const std::size_t bc = m.bucket_count();
    return static_cast<std::int64_t>(bc * (sizeof(typename EmMap::value_type) + sizeof(std::uint32_t) * 2U));
}

std::vector<std::uint64_t> make_unique_u64_keys(std::size_t n, std::uint64_t seed) {
    std::vector<std::uint64_t> keys(n);
    for (std::size_t i = 0; i < n; ++i) {
        keys[i] = benchkit::mix64(seed * 0x9e3779b97f4a7c15ULL + static_cast<std::uint64_t>(i) + 1ULL);
    }
    return keys;
}

std::vector<std::string> make_unique_strings(std::size_t n, std::uint64_t seed) {
    std::vector<std::string> out;
    out.reserve(n);
    char buf[32];
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t h = benchkit::mix64(seed + static_cast<std::uint64_t>(i));
        std::snprintf(buf, sizeof(buf), "k_%016llx_%06zx",
                      static_cast<unsigned long long>(h), i);
        out.emplace_back(buf);
    }
    return out;
}

// -----------------------------------------------------------------------------
// 1 & 2. Scalar Lookup (Hit / Miss / Zipf) for u64
// -----------------------------------------------------------------------------
template <typename MapT>
class LookupU64Kernel final : public benchkit::Kernel {
public:
    LookupU64Kernel(std::size_t table_n,
                    std::size_t query_n,
                    bool hits,
                    bool zipf,
                    std::uint64_t seed,
                    bool tracked_alloc,
                    bool is_vectab,
                    bool is_emhash)
        : map_(make_map(tracked_alloc)),
          is_vectab_(is_vectab),
          is_emhash_(is_emhash) {
        auto keys = make_unique_u64_keys(table_n, seed);
        map_.reserve(table_n);
        for (std::size_t i = 0; i < table_n; ++i) {
            map_.emplace(keys[i], keys[i] ^ 0xA5A5A5A55A5A5A5AULL);
        }

        queries_.resize(query_n);
        std::mt19937_64 rng(seed ^ 0x55AAULL);
        if (hits && zipf) {
            // Precompute Zipfian CDF (s = 1.05).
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

        // Compute oracle digest.
        std::uint64_t acc = 0;
        for (std::uint64_t q : queries_) {
            auto it = map_.find(q);
            if (it != map_.end()) {
                acc += it->second;
            } else {
                acc ^= 0x10101010ULL;
            }
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t acc = 0;
        for (std::size_t b = 0; b < batch; ++b) {
            acc = 0;
            for (std::uint64_t q : queries_) {
                auto it = map_.find(q);
                if (it != map_.end()) {
                    acc += it->second;
                } else {
                    acc ^= 0x10101010ULL;
                }
            }
            benchkit::do_not_optimize(acc);
        }
        last_ = acc;
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) {
            return {.ok = false, .error = "LookupU64 digest mismatch"};
        }
        return {.ok = true, .digest = last_, .peak_extra_bytes = reported_bytes()};
    }

private:
    static MapT make_map(bool /*tracked*/) { return MapT{}; }

    std::int64_t reported_bytes() const noexcept {
        if constexpr (requires(const MapT& m) { m.memory_usage_bytes(); }) {
            return static_cast<std::int64_t>(map_.memory_usage_bytes());
        } else if (is_emhash_) {
            if constexpr (requires(const MapT& m) { m.bucket_count(); }) {
                return estimate_emhash_bytes(map_);
            }
            return -1;
        } else {
            return counter_.peak_bytes;
        }
    }

    AllocCounter counter_{};
    MapT map_;
    bool is_vectab_;
    bool is_emhash_;
    std::vector<std::uint64_t> queries_{};
    std::uint64_t expected_ = 0;
    std::uint64_t last_ = 0;
};

// Specialization helper so TrackingAllocator-backed peers wire counter_ properly.
template <typename MapT>
class TrackedLookupU64Kernel final : public benchkit::Kernel {
public:
    TrackedLookupU64Kernel(std::size_t table_n,
                           std::size_t query_n,
                           bool hits,
                           bool zipf,
                           std::uint64_t seed)
        : map_(0, typename MapT::hasher{}, typename MapT::key_equal{},
               typename MapT::allocator_type(&counter_)) {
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
            if (it != map_.end()) {
                acc += it->second;
            } else {
                acc ^= 0x10101010ULL;
            }
        }
        expected_ = acc;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t acc = 0;
        for (std::size_t b = 0; b < batch; ++b) {
            acc = 0;
            for (std::uint64_t q : queries_) {
                auto it = map_.find(q);
                if (it != map_.end()) {
                    acc += it->second;
                } else {
                    acc ^= 0x10101010ULL;
                }
            }
            benchkit::do_not_optimize(acc);
        }
        last_ = acc;
    }

    benchkit::VerifyResult verify(std::size_t) override {
        if (last_ != expected_) {
            return {.ok = false, .error = "TrackedLookupU64 digest mismatch"};
        }
        return {.ok = true, .digest = last_, .peak_extra_bytes = counter_.peak_bytes};
    }

private:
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
        case ImplKind::Vectab:
            return std::make_unique<LookupU64Kernel<T::VectabMap>>(
                table_n, query_n, hits, zipf, seed, false, true, false);
        case ImplKind::UnorderedDense:
            return std::make_unique<TrackedLookupU64Kernel<T::DenseMap>>(
                table_n, query_n, hits, zipf, seed);
        case ImplKind::Phmap:
            return std::make_unique<TrackedLookupU64Kernel<T::PhmapMap>>(
                table_n, query_n, hits, zipf, seed);
        case ImplKind::Emhash8:
            return std::make_unique<LookupU64Kernel<T::EmhashMap>>(
                table_n, query_n, hits, zipf, seed, false, false, true);
        case ImplKind::StdUnordered:
            return std::make_unique<TrackedLookupU64Kernel<T::StdMap>>(
                table_n, query_n, hits, zipf, seed);
    }
    throw std::runtime_error("unreachable");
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
        case ImplKind::Vectab:
            return std::make_unique<LookupStringKernel<T::VectabMap, false, true>>(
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
    }
    throw std::runtime_error("unreachable");
}

// -----------------------------------------------------------------------------
// 3. Insert Grow (No Reserve) - u64 & string
// -----------------------------------------------------------------------------
template <typename MapT, typename KeyT, bool UseTracker>
class InsertGrowKernel final : public benchkit::Kernel {
public:
    InsertGrowKernel(std::vector<KeyT> keys) : keys_(std::move(keys)) {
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
        case ImplKind::Vectab:
            return std::make_unique<InsertGrowKernel<T::VectabMap, std::uint64_t, false>>(std::move(keys));
        case ImplKind::UnorderedDense:
            return std::make_unique<InsertGrowKernel<T::DenseMap, std::uint64_t, true>>(std::move(keys));
        case ImplKind::Phmap:
            return std::make_unique<InsertGrowKernel<T::PhmapMap, std::uint64_t, true>>(std::move(keys));
        case ImplKind::Emhash8:
            return std::make_unique<InsertGrowKernel<T::EmhashMap, std::uint64_t, false>>(std::move(keys));
        case ImplKind::StdUnordered:
            return std::make_unique<InsertGrowKernel<T::StdMap, std::uint64_t, true>>(std::move(keys));
    }
    throw std::runtime_error("unreachable");
}

std::unique_ptr<benchkit::Kernel> make_insert_string(std::string_view col,
                                                     std::size_t n,
                                                     std::uint64_t seed) {
    using T = MapTraits<std::string, std::uint64_t>;
    auto keys = make_unique_strings(n, seed);
    switch (parse_impl(col)) {
        case ImplKind::Vectab:
            return std::make_unique<InsertGrowKernel<T::VectabMap, std::string, false>>(std::move(keys));
        case ImplKind::UnorderedDense:
            return std::make_unique<InsertGrowKernel<T::DenseMap, std::string, true>>(std::move(keys));
        case ImplKind::Phmap:
            return std::make_unique<InsertGrowKernel<T::PhmapMap, std::string, true>>(std::move(keys));
        case ImplKind::Emhash8:
            return std::make_unique<InsertGrowKernel<T::EmhashMap, std::string, false>>(std::move(keys));
        case ImplKind::StdUnordered:
            return std::make_unique<InsertGrowKernel<T::StdMap, std::string, true>>(std::move(keys));
    }
    throw std::runtime_error("unreachable");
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

            // 10x table-capacity steady-state 50/50 erase + insert churn.
            for (std::size_t i = 0; i < churn_ops_; ++i) {
                const std::size_t idx = victim_idx_[i];
                map.erase(live[idx]);
                const std::uint64_t fresh = fresh_keys_[i];
                map.emplace(fresh, fresh);
                live[idx] = fresh;
            }

            // Post-churn miss probing exposes tombstone rot and sticky-overflow saturation.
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
        case ImplKind::Vectab:
            return std::make_unique<EraseChurnKernel<T::VectabMap, false>>(working_set, churn_ops, seed);
        case ImplKind::UnorderedDense:
            return std::make_unique<EraseChurnKernel<T::DenseMap, true>>(working_set, churn_ops, seed);
        case ImplKind::Phmap:
            return std::make_unique<EraseChurnKernel<T::PhmapMap, true>>(working_set, churn_ops, seed);
        case ImplKind::Emhash8:
            return std::make_unique<EraseChurnKernel<T::EmhashMap, false>>(working_set, churn_ops, seed);
        case ImplKind::StdUnordered:
            return std::make_unique<EraseChurnKernel<T::StdMap, true>>(working_set, churn_ops, seed);
    }
    throw std::runtime_error("unreachable");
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
        case ImplKind::Vectab:
            return std::make_unique<AdversarialKeysKernel<T::VectabMap, false>>(n, seed);
        case ImplKind::UnorderedDense:
            return std::make_unique<AdversarialKeysKernel<T::DenseMap, true>>(n, seed);
        case ImplKind::Phmap:
            return std::make_unique<AdversarialKeysKernel<T::PhmapMap, true>>(n, seed);
        case ImplKind::Emhash8:
            return std::make_unique<AdversarialKeysKernel<T::EmhashMap, false>>(n, seed);
        case ImplKind::StdUnordered:
            return std::make_unique<AdversarialKeysKernel<T::StdMap, true>>(n, seed);
    }
    throw std::runtime_error("unreachable");
}

// -----------------------------------------------------------------------------
// 6. Full Sequential Iteration (256K)
// -----------------------------------------------------------------------------
template <typename MapT, bool UseTracker>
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
            for (const auto entry : map_) {
                acc += entry.first ^ entry.second;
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
        case ImplKind::Vectab:
            return std::make_unique<IterateFullKernel<T::VectabMap, false>>(n, seed);
        case ImplKind::UnorderedDense:
            return std::make_unique<IterateFullKernel<T::DenseMap, true>>(n, seed);
        case ImplKind::Phmap:
            return std::make_unique<IterateFullKernel<T::PhmapMap, true>>(n, seed);
        case ImplKind::Emhash8:
            return std::make_unique<IterateFullKernel<T::EmhashMap, false>>(n, seed);
        case ImplKind::StdUnordered:
            return std::make_unique<IterateFullKernel<T::StdMap, true>>(n, seed);
    }
    throw std::runtime_error("unreachable");
}

// -----------------------------------------------------------------------------
// 7. Out-of-L3 Batch Lookup (1M entries, 16K mixed hit/miss queries)
// -----------------------------------------------------------------------------
template <typename MapT, bool UseTracker, bool UseFindBatch>
class BatchLookupKernel final : public benchkit::Kernel {
public:
    BatchLookupKernel(std::size_t table_n, std::size_t query_n, std::uint64_t seed)
        : map_(construct_map()), out_(query_n, nullptr) {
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
            if constexpr (UseFindBatch) {
                const auto& cmap = map_;
                cmap.find_batch(std::span<const std::uint64_t>{queries_},
                                std::span<const std::uint64_t*>{out_});
                for (const std::uint64_t* p : out_) {
                    if (p != nullptr) acc += *p;
                    else acc ^= 0x77777777ULL;
                }
            } else {
                for (std::size_t i = 0; i < queries_.size(); ++i) {
                    auto it = map_.find(queries_[i]);
                    out_[i] = (it != map_.end()) ? &it->second : nullptr;
                }
                for (const std::uint64_t* p : out_) {
                    if (p != nullptr) acc += *p;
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
    std::vector<const std::uint64_t*> out_{};
    std::uint64_t expected_ = 0;
    std::uint64_t last_ = 0;
};

std::unique_ptr<benchkit::Kernel> make_batch_lookup(std::string_view col,
                                                    std::size_t table_n,
                                                    std::size_t query_n,
                                                    std::uint64_t seed) {
    using T = MapTraits<std::uint64_t, std::uint64_t>;
    switch (parse_impl(col)) {
        case ImplKind::Vectab:
            return std::make_unique<BatchLookupKernel<T::VectabMap, false, true>>(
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
    }
    throw std::runtime_error("unreachable");
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> ALL_COLS = {
        "vectab/serial",
        "unordered-dense/serial",
        "phmap/serial",
        "emhash8/serial",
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
        .columns = ALL_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 8192U, 8192U, true, false, seed);
        },
    });
    reg.add_case({
        .id = "lookup_hit/u64_dram/1048576@serial",
        .operation = "lookup_hit",
        .axes = {{"workload", "u64_dram"}, {"length", "1048576"}},
        .work_units = 16384U,
        .unit = "items",
        .columns = ALL_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 1048576U, 16384U, true, false, seed);
        },
    });
    reg.add_case({
        .id = "lookup_hit/string_view/65536@serial",
        .operation = "lookup_hit",
        .axes = {{"workload", "string_view"}, {"length", "65536"}},
        .work_units = 16384U,
        .unit = "items",
        .columns = ALL_COLS,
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
        .columns = ALL_COLS,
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
        .columns = ALL_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 8192U, 8192U, false, false, seed);
        },
    });
    reg.add_case({
        .id = "lookup_miss/u64_dram/1048576@serial",
        .operation = "lookup_miss",
        .axes = {{"workload", "u64_dram"}, {"length", "1048576"}},
        .work_units = 16384U,
        .unit = "items",
        .columns = ALL_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_lookup_u64(col, 1048576U, 16384U, false, false, seed);
        },
    });
    reg.add_case({
        .id = "lookup_miss/string_view/65536@serial",
        .operation = "lookup_miss",
        .axes = {{"workload", "string_view"}, {"length", "65536"}},
        .work_units = 16384U,
        .unit = "items",
        .columns = ALL_COLS,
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
        .columns = ALL_COLS,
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
        .columns = ALL_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_insert_string(col, 65536U, seed);
        },
    });

    // 4. erase_churn (10x table capacity: 32K working set -> 327,680 erase+insert pairs + 32K misses)
    reg.add_case({
        .id = "erase_churn/u64_10x/32768@serial",
        .operation = "erase_churn",
        .axes = {{"workload", "u64_10x"}, {"length", "32768"}},
        .work_units = 327680U + 32768U,
        .unit = "items",
        .columns = ALL_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_erase_churn(col, 32768U, 327680U, seed);
        },
    });

    // 5. adversarial_keys (stride k << 16)
    reg.add_case({
        .id = "adversarial_keys/stride16_u64/16384@serial",
        .operation = "adversarial_keys",
        .axes = {{"workload", "stride16_u64"}, {"length", "16384"}},
        .work_units = 16384U,
        .unit = "items",
        .columns = ALL_COLS,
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
        .columns = ALL_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_iterate_full(col, 262144U, seed);
        },
    });

    // 7. batch_lookup (out-of-L3 1M table, 16K mixed queries)
    reg.add_case({
        .id = "batch_lookup/u64_dram/1048576@serial",
        .operation = "batch_lookup",
        .axes = {{"workload", "u64_dram"}, {"length", "1048576"}},
        .work_units = 16384U,
        .unit = "items",
        .columns = ALL_COLS,
        .prepare = [](std::string_view col, std::uint64_t seed) {
            return make_batch_lookup(col, 1048576U, 16384U, seed);
        },
    });

    return reg.run_cli(argc, argv);
}
