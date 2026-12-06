// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "vectab/detail/group.hpp"
#include "vectab/hash.hpp"

#if defined(_MSC_VER)
#include <xmmintrin.h>
#endif

namespace vectab::detail {

inline void prefetch_read(const void* ptr) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    __builtin_prefetch(ptr, 0, 1);
#elif defined(_MSC_VER)
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#else
    (void)ptr;
#endif
}

#if defined(__clang__) || defined(__GNUC__)
#define VECTAB_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define VECTAB_NOINLINE __declspec(noinline)
#else
#define VECTAB_NOINLINE
#endif

template <typename Hash, typename KeyEqual>
concept TransparentPair =
    requires {
        typename Hash::is_transparent;
        typename KeyEqual::is_transparent;
    };

// Shared open-addressing hash table core backing both flat_map and flat_set.
// Owns memory allocation, independent double-hashed triangular probing, self-healing
// OverflowFilter maintenance, exception-safe growth, iteration, and prefetch batch lookup.
template <typename Key, typename Value, typename Hash, typename KeyEqual>
class TableCore {
public:
    using Group = SelectGroupLayout<Key, Value, KeyEqual>;
    using size_type = std::size_t;
    static constexpr bool IS_SET = std::same_as<Value, EmptyValue>;
    static constexpr size_type NPOS = std::numeric_limits<size_type>::max();
    static constexpr std::uint32_t LAZY_ITER_MASK = 0x80000000U;

    struct MapEntryRef {
        const Key& first;
        Value& second;
    };

    struct ConstMapEntryRef {
        const Key& first;
        const Value& second;
    };

    template <typename Ref>
    struct ArrowProxy {
        Ref ref;
        [[nodiscard]] const Ref* operator->() const noexcept { return &ref; }
    };

    // Iterator layout (24 bytes):
    //   cur_ == nullptr marks end().
    //   slot_ directly indexes the active slot (zero tzcnt on dereference).
    //   rem_mask_ holds remaining occupied slots in *cur_ during iteration, or LAZY_ITER_MASK
    //   when produced by find()/emplace() so find() avoids reloading/computing occupied masks.
    template <bool IsConst>
    class Iterator {
    public:
        using GroupPtr = std::conditional_t<IsConst, const Group*, Group*>;
        using difference_type = std::ptrdiff_t;
        using iterator_category = std::forward_iterator_tag;
        using iterator_concept = std::forward_iterator_tag;
        using reference = std::conditional_t<
            IS_SET,
            const Key&,
            std::conditional_t<IsConst, ConstMapEntryRef, MapEntryRef>>;
        using value_type = std::conditional_t<IS_SET, Key, std::pair<const Key, Value>>;

        Iterator() noexcept = default;
        Iterator(const Iterator&) noexcept = default;
        Iterator& operator=(const Iterator&) noexcept = default;

        Iterator(GroupPtr cur, GroupPtr end, std::uint32_t slot, std::uint32_t rem_mask) noexcept
            : cur_(cur), end_(end), slot_(slot), rem_mask_(rem_mask) {}

        // Allow implicit conversion from mutable iterator to const_iterator.
        Iterator(const Iterator<false>& other) noexcept
            requires(IsConst)
            : cur_(other.cur_), end_(other.end_), slot_(other.slot_), rem_mask_(other.rem_mask_) {}

        [[nodiscard]] reference operator*() const noexcept {
            if constexpr (IS_SET) {
                return cur_->key_at(slot_);
            } else if constexpr (IsConst) {
                return ConstMapEntryRef{cur_->key_at(slot_), cur_->value_at(slot_)};
            } else {
                return MapEntryRef{cur_->key_at(slot_), cur_->value_at(slot_)};
            }
        }

        [[nodiscard]] auto operator->() const noexcept {
            if constexpr (IS_SET) {
                return &cur_->key_at(slot_);
            } else {
                return ArrowProxy<reference>{**this};
            }
        }

        Iterator& operator++() noexcept {
            if (static_cast<std::int32_t>(rem_mask_) > 0) [[likely]] {
                slot_ = static_cast<std::uint32_t>(std::countr_zero(rem_mask_));
                rem_mask_ &= rem_mask_ - 1U;
                return *this;
            }
            advance_slow();
            return *this;
        }

        Iterator operator++(int) noexcept {
            Iterator copy = *this;
            ++(*this);
            return copy;
        }

        template <bool OtherConst>
        [[nodiscard]] bool operator==(const Iterator<OtherConst>& other) const noexcept {
            return cur_ == other.cur_ && slot_ == other.slot_;
        }

    private:
        friend class TableCore;
        template <bool>
        friend class Iterator;

        void advance_slow() noexcept {
            if (rem_mask_ == LAZY_ITER_MASK) [[unlikely]] {
                const std::uint32_t higher = cur_->match_occupied() & (~((2U << slot_) - 1U));
                if (higher != 0U) {
                    slot_ = static_cast<std::uint32_t>(std::countr_zero(higher));
                    rem_mask_ = higher & (higher - 1U);
                    return;
                }
            }
            ++cur_;
            while (cur_ != end_) {
                const std::uint32_t occ = cur_->match_occupied();
                if (occ != 0U) {
                    slot_ = static_cast<std::uint32_t>(std::countr_zero(occ));
                    rem_mask_ = occ & (occ - 1U);
                    return;
                }
                ++cur_;
            }
            cur_ = nullptr;
            slot_ = 0U;
            rem_mask_ = 0U;
        }

        GroupPtr cur_ = nullptr;
        GroupPtr end_ = nullptr;
        std::uint32_t slot_ = 0U;
        std::uint32_t rem_mask_ = 0U;
    };

    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;

    TableCore() noexcept(std::is_nothrow_default_constructible_v<Hash>
                         && std::is_nothrow_default_constructible_v<KeyEqual>) = default;

    explicit TableCore(size_type expected_elements,
                       const Hash& hash = Hash{},
                       const KeyEqual& eq = KeyEqual{})
        : hash_(hash), eq_(eq) {
        if (expected_elements > 0U) {
            reserve(expected_elements);
        }
    }

    TableCore(const TableCore& other) : hash_(other.hash_), eq_(other.eq_) {
        if (other.size_ == 0U) {
            return;
        }
        const size_type num_groups = other.group_count();
        GroupAllocation alloc = allocate_groups(num_groups);
        const std::uint32_t new_shift = shift_for(num_groups);
        for (size_type gi = 0; gi < num_groups; ++gi) {
            const Group& src = other.groups_[gi];
            std::uint32_t occ = src.match_occupied();
            while (occ != 0U) {
                const auto slot = static_cast<size_type>(std::countr_zero(occ));
                const std::uint64_t h = mix_hash(src.key_at(slot));
                if constexpr (IS_SET) {
                    insert_unique_into(alloc.ptr, num_groups - 1U, new_shift, h, src.key_at(slot));
                } else {
                    insert_unique_into(alloc.ptr, num_groups - 1U, new_shift, h, src.key_at(slot),
                                       src.value_at(slot));
                }
                occ &= occ - 1U;
            }
        }
        groups_ = alloc.release();
        group_mask_ = num_groups - 1U;
        shift_ = new_shift;
        size_ = other.size_;
        max_size_ = max_size_for(num_groups);
    }

    TableCore(TableCore&& other) noexcept
        : groups_(std::exchange(other.groups_, nullptr)),
          group_mask_(std::exchange(other.group_mask_, 0U)),
          size_(std::exchange(other.size_, 0U)),
          max_size_(std::exchange(other.max_size_, 0U)),
          shift_(std::exchange(other.shift_, 0U)),
          hash_(std::move(other.hash_)),
          eq_(std::move(other.eq_)) {}

    TableCore& operator=(const TableCore& other) {
        if (this != &other) {
            TableCore copy(other);
            swap(copy);
        }
        return *this;
    }

    TableCore& operator=(TableCore&& other) noexcept {
        if (this != &other) {
            destroy_and_deallocate();
            groups_ = std::exchange(other.groups_, nullptr);
            group_mask_ = std::exchange(other.group_mask_, 0U);
            size_ = std::exchange(other.size_, 0U);
            max_size_ = std::exchange(other.max_size_, 0U);
            shift_ = std::exchange(other.shift_, 0U);
            hash_ = std::move(other.hash_);
            eq_ = std::move(other.eq_);
        }
        return *this;
    }

    ~TableCore() noexcept { destroy_and_deallocate(); }

    void swap(TableCore& other) noexcept {
        using std::swap;
        swap(groups_, other.groups_);
        swap(group_mask_, other.group_mask_);
        swap(size_, other.size_);
        swap(max_size_, other.max_size_);
        swap(shift_, other.shift_);
        swap(hash_, other.hash_);
        swap(eq_, other.eq_);
    }

    [[nodiscard]] bool empty() const noexcept { return size_ == 0U; }
    [[nodiscard]] size_type size() const noexcept { return size_; }
    [[nodiscard]] size_type capacity() const noexcept { return max_size_; }
    [[nodiscard]] size_type bucket_count() const noexcept {
        return groups_ == nullptr ? 0U : (group_mask_ + 1U) * Group::SLOTS;
    }
    [[nodiscard]] size_type memory_usage_bytes() const noexcept {
        return groups_ == nullptr ? 0U : (group_mask_ + 1U) * sizeof(Group);
    }
    [[nodiscard]] float max_load_factor() const noexcept {
        return static_cast<float>(Group::LOAD_NUM) / static_cast<float>(Group::LOAD_DEN);
    }
    [[nodiscard]] float load_factor() const noexcept {
        const size_type slots = bucket_count();
        return slots == 0U ? 0.0F : static_cast<float>(size_) / static_cast<float>(slots);
    }
    [[nodiscard]] const Hash& hash_function() const noexcept { return hash_; }
    [[nodiscard]] const KeyEqual& key_eq() const noexcept { return eq_; }

    [[nodiscard]] iterator begin() noexcept { return first_occupied<false>(); }
    [[nodiscard]] const_iterator begin() const noexcept { return first_occupied<true>(); }
    [[nodiscard]] const_iterator cbegin() const noexcept { return first_occupied<true>(); }
    [[nodiscard]] iterator end() noexcept { return iterator{}; }
    [[nodiscard]] const_iterator end() const noexcept { return const_iterator{}; }
    [[nodiscard]] const_iterator cend() const noexcept { return const_iterator{}; }

    void clear() noexcept {
        if (groups_ == nullptr || size_ == 0U) {
            return;
        }
        const size_type num_groups = group_mask_ + 1U;
        for (size_type i = 0; i < num_groups; ++i) {
            groups_[i].destroy_all();
        }
        size_ = 0U;
    }

    void reserve(size_type count) {
        if (count > max_size_) {
            rehash_groups(groups_needed_for(count));
        }
    }

    void rehash(size_type min_slots) {
        const size_type min_groups_for_size = size_ == 0U ? 0U : groups_needed_for(size_);
        const size_type req_groups =
            min_slots == 0U ? 0U : next_pow2_min2((min_slots + Group::SLOTS - 1U) / Group::SLOTS);
        const size_type target_groups =
            req_groups > min_groups_for_size ? req_groups : min_groups_for_size;
        if (target_groups == 0U) {
            destroy_and_deallocate();
            return;
        }
        rehash_groups(target_groups);
    }

    void shrink_to_fit() {
        if (size_ == 0U) {
            destroy_and_deallocate();
            return;
        }
        const size_type minimal_groups = groups_needed_for(size_);
        if (minimal_groups < group_count()) {
            rehash_groups(minimal_groups);
        }
    }

    template <typename Query>
    [[nodiscard]] iterator find(const Query& key) {
        return find_iter<false>(key);
    }

    template <typename Query>
    [[nodiscard]] const_iterator find(const Query& key) const {
        return find_iter<true>(key);
    }

    template <typename Query>
    [[nodiscard]] bool contains(const Query& key) const {
        if (groups_ == nullptr) [[unlikely]] {
            return false;
        }
        const std::uint64_t h = mix_hash(key);
        const size_type g0 = primary_group(h);
        const Group& g = groups_[g0];
        if (try_match_group(g, key, h, [](std::uint32_t) noexcept {})) [[likely]] {
            return true;
        }
        if (!g.may_have_overflow(h)) [[likely]] {
            return false;
        }
        return find_overflow(key, h, g0).first != nullptr;
    }

    template <typename Query>
    [[nodiscard]] size_type count(const Query& key) const {
        return contains(key) ? 1U : 0U;
    }

    template <typename Query, typename ValuePtr>
        requires(!IS_SET && std::same_as<ValuePtr, const Value*>)
    void find_batch(std::span<const Query> keys, std::span<ValuePtr> out) const {
        find_batch_impl(keys, out);
    }

    template <typename Query>
        requires(!IS_SET)
    void find_batch(std::span<const Query> keys, std::span<Value*> out) {
        find_batch_impl(keys, out);
    }

    template <typename Query>
    void contains_batch(std::span<const Query> keys, std::span<std::uint8_t> out) const {
        if (keys.size() != out.size()) {
            throw std::invalid_argument(
                "vectab::contains_batch: keys and out spans must match in size");
        }
        if (groups_ == nullptr) [[unlikely]] {
            if (!out.empty()) {
                std::memset(out.data(), 0, out.size());
            }
            return;
        }
        run_batch_pipeline(
            keys,
            [&](size_type i, const Group*, std::uint32_t) noexcept { out[i] = 1U; },
            [&](size_type i) noexcept { out[i] = 0U; });
    }

    template <typename KeyArg, typename... ValArgs>
    std::pair<iterator, bool> try_emplace_impl(KeyArg&& key, ValArgs&&... val_args) {
        const std::uint64_t h = mix_hash(key);
        if (groups_ == nullptr) [[unlikely]] {
            rehash_groups(2U);
            return insert_unique_after_hash(h, std::forward<KeyArg>(key),
                                            std::forward<ValArgs>(val_args)...);
        }

        const size_type g0 = primary_group(h);
        Group& home = groups_[g0];
        std::uint32_t existing = 0U;
        if (try_match_group(home, key, h, [&](std::uint32_t s) noexcept { existing = s; })) {
            return {make_lazy_iter<false>(&home, existing), false};
        }

        if (!home.may_have_overflow(h)) [[likely]] {
            if (size_ >= max_size_) [[unlikely]] {
                rehash_groups((group_mask_ + 1U) * 2U);
                return insert_unique_after_hash(h, std::forward<KeyArg>(key),
                                                std::forward<ValArgs>(val_args)...);
            }
            const std::uint32_t empty_mask = home.match_empty();
            if (empty_mask != 0U) [[likely]] {
                const auto slot = static_cast<std::uint32_t>(std::countr_zero(empty_mask));
                home.emplace_at(slot, h, std::forward<KeyArg>(key),
                                std::forward<ValArgs>(val_args)...);
                ++size_;
                return {make_lazy_iter<false>(&home, slot), true};
            }
        }

        return try_emplace_slow(g0, h, std::forward<KeyArg>(key),
                                std::forward<ValArgs>(val_args)...);
    }

    template <typename Query>
    size_type erase_key(const Query& key) {
        if (groups_ == nullptr) [[unlikely]] {
            return 0U;
        }
        const std::uint64_t h = mix_hash(key);
        size_type idx = primary_group(h);

        {
            Group& g = groups_[idx];
            std::uint32_t found = 0U;
            if (try_match_group(g, key, h, [&](std::uint32_t s) noexcept { found = s; })) [[likely]] {
                g.erase_at(found);
                --size_;
                return 1U;
            }
            if (!g.may_have_overflow(h)) [[likely]] {
                return 0U;
            }
        }

        const size_type step = probe_step(h);
        size_type delta = step;
        for (size_type depth = 1U; depth <= group_mask_; ++depth) {
            idx = (idx + delta) & group_mask_;
            delta += step;
            Group& g = groups_[idx];
            std::uint32_t found = 0U;
            if (try_match_group(g, key, h, [&](std::uint32_t s) noexcept { found = s; })) {
                g.erase_at(found);
                --size_;
                update_predecessors<false>(groups_, group_mask_, shift_, h, depth);
                return 1U;
            }
            if (!g.may_have_overflow(h)) [[likely]] {
                return 0U;
            }
        }
        return 0U;
    }

    iterator erase_pos(const_iterator pos) noexcept(
        std::is_nothrow_invocable_v<const Hash&, const Key&>) {
        const auto gi = static_cast<size_type>(pos.cur_ - groups_);
        const auto slot = static_cast<size_type>(pos.slot_);
        const std::uint64_t h = mix_hash(groups_[gi].key_at(slot));

        groups_[gi].erase_at(slot);
        --size_;

        size_type p_idx = primary_group(h);
        if (p_idx != gi) {
            const size_type step = probe_step(h);
            size_type delta = step;
            while (p_idx != gi) {
                groups_[p_idx].dec_overflow(h);
                p_idx = (p_idx + delta) & group_mask_;
                delta += step;
            }
        }

        Group* const cur = groups_ + gi;
        Group* const end_ptr = groups_end();
        const std::uint32_t higher = cur->match_occupied() & (~((2U << pos.slot_) - 1U));
        if (higher != 0U) {
            const auto next_slot = static_cast<std::uint32_t>(std::countr_zero(higher));
            return iterator(cur, end_ptr, next_slot, higher & (higher - 1U));
        }
        iterator next_it(cur, end_ptr, 0U, 0U);
        next_it.advance_slow();
        return next_it;
    }

private:
    struct GroupAllocation {
        Group* ptr = nullptr;
        size_type count = 0U;

        GroupAllocation() noexcept = default;
        GroupAllocation(Group* p, size_type n) noexcept : ptr(p), count(n) {}
        GroupAllocation(const GroupAllocation&) = delete;
        GroupAllocation& operator=(const GroupAllocation&) = delete;

        ~GroupAllocation() noexcept {
            if (ptr != nullptr) {
                for (size_type i = 0; i < count; ++i) {
                    ptr[i].destroy_all();
                }
                ::operator delete(ptr, std::align_val_t{alignof(Group)});
            }
        }

        Group* release() noexcept {
            count = 0U;
            return std::exchange(ptr, nullptr);
        }
    };

    [[nodiscard]] static GroupAllocation allocate_groups(size_type num_groups) {
        const size_type bytes = num_groups * sizeof(Group);
        void* const raw = ::operator new(bytes, std::align_val_t{alignof(Group)});
        std::memset(raw, 0, bytes);
        auto* const ptr = static_cast<Group*>(raw);
        for (size_type i = 0; i < num_groups; ++i) {
            std::construct_at(ptr + i);
        }
        return GroupAllocation(ptr, num_groups);
    }

    void destroy_and_deallocate() noexcept {
        if (groups_ == nullptr) {
            return;
        }
        const size_type num_groups = group_mask_ + 1U;
        for (size_type i = 0; i < num_groups; ++i) {
            groups_[i].destroy_all();
        }
        ::operator delete(groups_, std::align_val_t{alignof(Group)});
        groups_ = nullptr;
        group_mask_ = 0U;
        size_ = 0U;
        max_size_ = 0U;
        shift_ = 0U;
    }

    [[nodiscard]] size_type group_count() const noexcept {
        return groups_ == nullptr ? 0U : group_mask_ + 1U;
    }

    [[nodiscard]] Group* groups_end() noexcept {
        return groups_ == nullptr ? nullptr : groups_ + group_mask_ + 1U;
    }

    [[nodiscard]] const Group* groups_end() const noexcept {
        return groups_ == nullptr ? nullptr : groups_ + group_mask_ + 1U;
    }

    [[nodiscard]] static constexpr size_type next_pow2_min2(size_type n) noexcept {
        return n <= 2U ? 2U : std::bit_ceil(n);
    }

    [[nodiscard]] static constexpr std::uint32_t shift_for(size_type num_groups) noexcept {
        return static_cast<std::uint32_t>(64U - static_cast<unsigned>(std::countr_zero(num_groups)));
    }

    [[nodiscard]] static constexpr size_type max_size_for(size_type num_groups) noexcept {
        const size_type total_slots = num_groups * Group::SLOTS;
        const size_type scaled = (total_slots * Group::LOAD_NUM) / Group::LOAD_DEN;
        return scaled >= total_slots ? total_slots - 1U : (scaled == 0U ? 1U : scaled);
    }

    [[nodiscard]] static constexpr size_type groups_needed_for(size_type element_count) noexcept {
        if (element_count == 0U) {
            return 2U;
        }
        const size_type min_slots =
            ((element_count * Group::LOAD_DEN) + Group::LOAD_NUM - 1U) / Group::LOAD_NUM;
        size_type groups = next_pow2_min2((min_slots + Group::SLOTS - 1U) / Group::SLOTS);
        while (max_size_for(groups) < element_count) {
            groups *= 2U;
        }
        return groups;
    }

    template <typename Query>
    [[nodiscard]] std::uint64_t mix_hash(const Query& key) const
        noexcept(std::is_nothrow_invocable_v<const Hash&, const Query&>) {
        const auto raw = static_cast<std::uint64_t>(hash_(key));
        if constexpr (IsAvalanching<Hash>) {
            return raw;
        } else {
            return mix64(raw);
        }
    }

    [[nodiscard]] size_type primary_group(std::uint64_t h) const noexcept {
        return static_cast<size_type>(h >> shift_);
    }

    [[nodiscard]] static constexpr size_type probe_step(std::uint64_t h) noexcept {
        return static_cast<size_type>((h >> 12U) | 1U);
    }

    // Single matching primitive for both DirectSimdGroup and TagSimdGroup: avoids computing
    // countr_zero on misses and avoids sentinel-slot comparisons on hits.
    template <typename Query, typename OnHit>
    [[nodiscard]] bool try_match_group(const Group& g,
                                       const Query& key,
                                       std::uint64_t h,
                                       OnHit&& on_hit) const {
        if constexpr (Group::IS_EXACT_MATCH) {
            const std::uint32_t lanes = g.match_key_lanes(key, h);
            if (lanes != 0U) [[likely]] {
                on_hit(static_cast<std::uint32_t>(std::countr_zero(lanes))
                       - Group::KEY_LANE_OFFSET);
                return true;
            }
            return false;
        } else {
            std::uint32_t mask = g.match_key(key, h);
            while (mask != 0U) {
                const auto slot = static_cast<std::uint32_t>(std::countr_zero(mask));
                if (eq_(g.key_at(slot), key)) [[likely]] {
                    on_hit(slot);
                    return true;
                }
                mask &= mask - 1U;
            }
            return false;
        }
    }

    template <bool Increment>
    static void update_predecessors(Group* base,
                                    size_type mask,
                                    std::uint32_t shift,
                                    std::uint64_t h,
                                    size_type depth) noexcept {
        size_type idx = static_cast<size_type>(h >> shift);
        const size_type step = probe_step(h);
        size_type delta = step;
        for (size_type d = 0; d < depth; ++d) {
            if constexpr (Increment) {
                base[idx].inc_overflow(h);
            } else {
                base[idx].dec_overflow(h);
            }
            idx = (idx + delta) & mask;
            delta += step;
        }
    }

    template <typename KeyArg, typename... ValArgs>
    static std::pair<Group*, std::uint32_t> insert_unique_into(Group* base,
                                                               size_type mask,
                                                               std::uint32_t shift,
                                                               std::uint64_t h,
                                                               KeyArg&& key,
                                                               ValArgs&&... val_args) {
        size_type idx = static_cast<size_type>(h >> shift);
        const size_type step = probe_step(h);
        size_type delta = step;
        for (size_type depth = 0;; ++depth) {
            const std::uint32_t empty_mask = base[idx].match_empty();
            if (empty_mask != 0U) [[likely]] {
                const auto slot = static_cast<std::uint32_t>(std::countr_zero(empty_mask));
                base[idx].emplace_at(slot, h, std::forward<KeyArg>(key),
                                     std::forward<ValArgs>(val_args)...);
                if (depth > 0U) {
                    update_predecessors<true>(base, mask, shift, h, depth);
                }
                return {base + idx, slot};
            }
            idx = (idx + delta) & mask;
            delta += step;
        }
    }

    template <typename KeyArg, typename... ValArgs>
    std::pair<iterator, bool> insert_unique_after_hash(std::uint64_t h,
                                                       KeyArg&& key,
                                                       ValArgs&&... val_args) {
        const auto [gp, slot] = insert_unique_into(groups_, group_mask_, shift_, h,
                                                   std::forward<KeyArg>(key),
                                                   std::forward<ValArgs>(val_args)...);
        ++size_;
        return {make_lazy_iter<false>(gp, slot), true};
    }

    template <typename KeyArg, typename... ValArgs>
    VECTAB_NOINLINE std::pair<iterator, bool> try_emplace_slow(size_type g0,
                                                               std::uint64_t h,
                                                               KeyArg&& key,
                                                               ValArgs&&... val_args) {
        size_type idx = g0;
        const size_type step = probe_step(h);
        size_type delta = step;
        size_type target_group = NPOS;
        std::uint32_t target_slot = 0U;
        size_type target_depth = 0U;
        size_type depth = 0U;

        if (const std::uint32_t em0 = groups_[g0].match_empty(); em0 != 0U) {
            target_group = g0;
            target_slot = static_cast<std::uint32_t>(std::countr_zero(em0));
            target_depth = 0U;
        }

        if (groups_[g0].may_have_overflow(h)) {
            while (depth < group_mask_) {
                idx = (idx + delta) & group_mask_;
                delta += step;
                ++depth;
                Group& g = groups_[idx];
                std::uint32_t found = 0U;
                if (try_match_group(g, key, h, [&](std::uint32_t s) noexcept { found = s; })) {
                    return {make_lazy_iter<false>(&g, found), false};
                }
                if (target_group == NPOS) {
                    if (const std::uint32_t em = g.match_empty(); em != 0U) {
                        target_group = idx;
                        target_slot = static_cast<std::uint32_t>(std::countr_zero(em));
                        target_depth = depth;
                    }
                }
                if (!g.may_have_overflow(h)) {
                    break;
                }
            }
        }

        if (size_ >= max_size_) [[unlikely]] {
            rehash_groups((group_mask_ + 1U) * 2U);
            return insert_unique_after_hash(h, std::forward<KeyArg>(key),
                                            std::forward<ValArgs>(val_args)...);
        }

        while (target_group == NPOS) {
            idx = (idx + delta) & group_mask_;
            delta += step;
            ++depth;
            if (const std::uint32_t em = groups_[idx].match_empty(); em != 0U) {
                target_group = idx;
                target_slot = static_cast<std::uint32_t>(std::countr_zero(em));
                target_depth = depth;
            }
        }

        groups_[target_group].emplace_at(target_slot, h, std::forward<KeyArg>(key),
                                         std::forward<ValArgs>(val_args)...);
        if (target_depth > 0U) {
            update_predecessors<true>(groups_, group_mask_, shift_, h, target_depth);
        }
        ++size_;
        return {make_lazy_iter<false>(&groups_[target_group], target_slot), true};
    }

    VECTAB_NOINLINE void rehash_groups(size_type new_num_groups) {
        GroupAllocation alloc = allocate_groups(new_num_groups);
        const size_type new_mask = new_num_groups - 1U;
        const std::uint32_t new_shift = shift_for(new_num_groups);

        if (groups_ != nullptr && size_ > 0U) {
            const size_type old_num_groups = group_mask_ + 1U;
            for (size_type gi = 0; gi < old_num_groups; ++gi) {
                Group& src = groups_[gi];
                std::uint32_t occ = src.match_occupied();
                while (occ != 0U) {
                    const auto slot = static_cast<size_type>(std::countr_zero(occ));
                    const std::uint64_t h = mix_hash(src.key_at(slot));
                    if constexpr (IS_SET) {
                        insert_unique_into(alloc.ptr, new_mask, new_shift, h,
                                           std::move_if_noexcept(const_cast<Key&>(src.key_at(slot))));
                    } else {
                        insert_unique_into(alloc.ptr, new_mask, new_shift, h,
                                           std::move_if_noexcept(const_cast<Key&>(src.key_at(slot))),
                                           std::move_if_noexcept(src.value_at(slot)));
                    }
                    occ &= occ - 1U;
                }
            }
        }

        Group* const old_groups = groups_;
        const size_type old_count = group_count();
        groups_ = alloc.release();
        group_mask_ = new_mask;
        shift_ = new_shift;
        max_size_ = max_size_for(new_num_groups);

        if (old_groups != nullptr) {
            for (size_type i = 0; i < old_count; ++i) {
                old_groups[i].destroy_all();
            }
            ::operator delete(old_groups, std::align_val_t{alignof(Group)});
        }
    }

    template <typename Query>
    [[nodiscard]] std::pair<const Group*, std::uint32_t> find_overflow(const Query& key,
                                                                       std::uint64_t h,
                                                                       size_type g0) const {
        size_type idx = g0;
        const size_type step = probe_step(h);
        size_type delta = step;
        for (size_type probed = 1U; probed <= group_mask_; ++probed) {
            idx = (idx + delta) & group_mask_;
            delta += step;
            const Group& g = groups_[idx];
            std::uint32_t found = 0U;
            if (try_match_group(g, key, h, [&](std::uint32_t s) noexcept { found = s; })) {
                return {&g, found};
            }
            if (!g.may_have_overflow(h)) [[likely]] {
                return {nullptr, 0U};
            }
        }
        return {nullptr, 0U};
    }

    template <bool IsConst, typename Query>
    [[nodiscard]] Iterator<IsConst> find_iter(const Query& key) const {
        if (groups_ == nullptr) [[unlikely]] {
            return Iterator<IsConst>{};
        }
        const std::uint64_t h = mix_hash(key);
        const size_type g0 = primary_group(h);
        const Group& g = groups_[g0];
        std::uint32_t slot = 0U;
        if (try_match_group(g, key, h, [&](std::uint32_t s) noexcept { slot = s; })) [[likely]] {
            return make_lazy_iter<IsConst>(&g, slot);
        }
        if (!g.may_have_overflow(h)) [[likely]] {
            return Iterator<IsConst>{};
        }
        const auto [found_g, found_slot] = find_overflow(key, h, g0);
        return found_g != nullptr ? make_lazy_iter<IsConst>(found_g, found_slot)
                                  : Iterator<IsConst>{};
    }

    template <typename Query, typename OnHit, typename OnMiss>
    void run_batch_pipeline(std::span<const Query> keys, OnHit&& on_hit, OnMiss&& on_miss) const {
        const size_type n = keys.size();
        if (n == 0U) {
            return;
        }
        constexpr size_type WINDOW = 16U;
        struct Pending {
            std::uint64_t hash;
            const Group* g_ptr;
        };
        Pending ring[WINDOW];
        const size_type prime = n < WINDOW ? n : WINDOW;
        for (size_type i = 0; i < prime; ++i) {
            const std::uint64_t h = mix_hash(keys[i]);
            const Group* const gp = &groups_[primary_group(h)];
            ring[i] = {h, gp};
            prefetch_read(gp);
        }

        auto resolve = [&](size_type i, const Pending& cur) {
            if (try_match_group(*cur.g_ptr, keys[i], cur.hash,
                                [&](std::uint32_t s) noexcept { on_hit(i, cur.g_ptr, s); })) [[likely]] {
                return;
            }
            if (!cur.g_ptr->may_have_overflow(cur.hash)) [[likely]] {
                on_miss(i);
                return;
            }
            const auto g0 = static_cast<size_type>(cur.g_ptr - groups_);
            const auto [fg, fslot] = find_overflow(keys[i], cur.hash, g0);
            if (fg != nullptr) {
                on_hit(i, fg, fslot);
            } else {
                on_miss(i);
            }
        };

        const size_type main_end = n > WINDOW ? n - WINDOW : 0U;
        for (size_type i = 0; i < main_end; ++i) {
            const Pending cur = ring[i & (WINDOW - 1U)];
            const std::uint64_t nh = mix_hash(keys[i + WINDOW]);
            const Group* const ngp = &groups_[primary_group(nh)];
            ring[i & (WINDOW - 1U)] = {nh, ngp};
            prefetch_read(ngp);
            resolve(i, cur);
        }
        for (size_type i = main_end; i < n; ++i) {
            resolve(i, ring[i & (WINDOW - 1U)]);
        }
    }

    template <typename Query, typename ValuePtr>
    void find_batch_impl(std::span<const Query> keys, std::span<ValuePtr> out) const {
        if (keys.size() != out.size()) {
            throw std::invalid_argument("vectab::find_batch: keys and out spans must match in size");
        }
        if (groups_ == nullptr) [[unlikely]] {
            for (ValuePtr& p : out) {
                p = nullptr;
            }
            return;
        }
        run_batch_pipeline(
            keys,
            [&](size_type i, const Group* gp, std::uint32_t slot) noexcept {
                if constexpr (std::is_const_v<std::remove_pointer_t<ValuePtr>>) {
                    out[i] = &gp->value_at(slot);
                } else {
                    out[i] = &const_cast<Group*>(gp)->value_at(slot);
                }
            },
            [&](size_type i) noexcept { out[i] = nullptr; });
    }

    template <bool IsConst>
    [[nodiscard]] Iterator<IsConst> make_lazy_iter(const Group* gp,
                                                   std::uint32_t slot) const noexcept {
        using Ptr = std::conditional_t<IsConst, const Group*, Group*>;
        Ptr end_ptr = const_cast<Ptr>(groups_ + group_mask_ + 1U);
        return Iterator<IsConst>(const_cast<Ptr>(gp), end_ptr, slot, LAZY_ITER_MASK);
    }

    template <bool IsConst>
    [[nodiscard]] Iterator<IsConst> first_occupied() const noexcept {
        using Ptr = std::conditional_t<IsConst, const Group*, Group*>;
        if (groups_ == nullptr || size_ == 0U) {
            return Iterator<IsConst>{};
        }
        Ptr cur = const_cast<Ptr>(groups_);
        Ptr end_ptr = cur + group_mask_ + 1U;
        while (cur != end_ptr) {
            const std::uint32_t occ = cur->match_occupied();
            if (occ != 0U) {
                const auto slot = static_cast<std::uint32_t>(std::countr_zero(occ));
                return Iterator<IsConst>(cur, end_ptr, slot, occ & (occ - 1U));
            }
            ++cur;
        }
        return Iterator<IsConst>{};
    }

    Group* groups_ = nullptr;
    size_type group_mask_ = 0U;
    size_type size_ = 0U;
    size_type max_size_ = 0U;
    std::uint32_t shift_ = 0U;
    [[no_unique_address]] Hash hash_{};
    [[no_unique_address]] KeyEqual eq_{};
};

#undef VECTAB_NOINLINE

}  // namespace vectab::detail
