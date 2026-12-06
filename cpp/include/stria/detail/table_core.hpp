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

#include "stria/detail/group.hpp"
#include "stria/detail/probe_engine.hpp"
#include "stria/hash.hpp"

namespace stria::detail {

// Shared open-addressing hash table core backing both flat_map and flat_set.
// Owns memory allocation via ByteAllocator, independent double-hashed triangular probing
// via ProbeSeq/GroupProber, self-healing OverflowFilter maintenance, exception-safe growth,
// single-branch iteration, and single-pass prefetch batch lookup.
template <typename Key,
          typename Value,
          typename Hash,
          typename KeyEqual,
          ByteAllocator Allocator = AlignedHeapAllocator>
class TableCore {
public:
    using Group = SelectGroupLayout<Key, Value, KeyEqual>;
    using Prober = GroupProber<Group>;
    using OccMask = typename Group::OccMask;
    using OccBits = typename OccMask::bits_type;
    using SignedOccBits = std::make_signed_t<OccBits>;
    using size_type = std::size_t;
    static constexpr bool IS_SET = std::same_as<Value, EmptyValue>;
    static constexpr size_type NPOS = std::numeric_limits<size_type>::max();
    static constexpr OccBits LAZY_ITER_MASK =
        static_cast<OccBits>(OccBits{1} << (sizeof(OccBits) * 8U - 1U));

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

    // Iterator layout:
    //   cur_ == nullptr marks end() (invariant: slot_ == 0 at end()).
    //   slot_ directly indexes the active slot (zero tzcnt on dereference).
    //   rem_mask_ holds remaining canonical occupied lane bits in *cur_, or LAZY_ITER_MASK
    //   when produced by find()/emplace() so find() avoids reloading occupied masks.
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

        Iterator(GroupPtr cur, GroupPtr end, std::uint32_t slot, OccBits rem_mask) noexcept
            : cur_(cur), end_(end), slot_(slot), rem_mask_(rem_mask) {}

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
            if (static_cast<SignedOccBits>(rem_mask_) > 0) [[likely]] {
                OccMask rem{rem_mask_};
                slot_ = rem.pop_first();
                rem_mask_ = rem.raw();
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

        // Single-branch comparison against end() (constant-folds to cur_ == nullptr when
        // other is default-constructed end()) while preserving full iterator equality.
        template <bool OtherConst>
        [[nodiscard]] bool operator==(const Iterator<OtherConst>& other) const noexcept {
            if (cur_ != other.cur_) {
                return false;
            }
            return other.cur_ == nullptr || slot_ == other.slot_;
        }

        [[nodiscard]] bool operator==(std::default_sentinel_t) const noexcept {
            return cur_ == nullptr;
        }

    private:
        friend class TableCore;
        template <bool>
        friend class Iterator;

        void advance_slow() noexcept {
            if (rem_mask_ == LAZY_ITER_MASK) [[unlikely]] {
                OccMask higher = cur_->match_occupied().higher_than(slot_);
                if (higher.any()) {
                    slot_ = higher.pop_first();
                    rem_mask_ = higher.raw();
                    return;
                }
            }
            ++cur_;
            while (cur_ != end_) {
                OccMask occ = cur_->match_occupied();
                if (occ.any()) {
                    slot_ = occ.pop_first();
                    rem_mask_ = occ.raw();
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
        OccBits rem_mask_ = 0U;
    };

    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;

    TableCore() noexcept(std::is_nothrow_default_constructible_v<Hash>
                         && std::is_nothrow_default_constructible_v<KeyEqual>
                         && std::is_nothrow_default_constructible_v<Allocator>) = default;

    explicit TableCore(size_type expected_elements,
                       const Hash& hash = Hash{},
                       const KeyEqual& eq = KeyEqual{},
                       const Allocator& alloc = Allocator{})
        : hash_(hash), eq_(eq), alloc_(alloc) {
        if (expected_elements > 0U) {
            reserve(expected_elements);
        }
    }

    TableCore(const TableCore& other)
        : hash_(other.hash_), eq_(other.eq_), alloc_(other.alloc_) {
        if (other.size_ == 0U) {
            return;
        }
        const size_type num_groups = other.group_count();
        GroupAllocation<Group, Allocator> alloc_guard(alloc_, num_groups);
        const std::uint32_t new_shift = shift_for(num_groups);
        for (size_type gi = 0; gi < num_groups; ++gi) {
            const Group& src = other.groups_[gi];
            OccMask occ = src.match_occupied();
            while (occ.any()) {
                const auto slot = static_cast<size_type>(occ.pop_first());
                const std::uint64_t h = mix_hash(hash_, src.key_at(slot));
                if constexpr (IS_SET) {
                    insert_unique_into(alloc_guard.ptr, num_groups - 1U, new_shift, h,
                                       src.key_at(slot));
                } else {
                    insert_unique_into(alloc_guard.ptr, num_groups - 1U, new_shift, h,
                                       src.key_at(slot), src.value_at(slot));
                }
            }
        }
        groups_ = alloc_guard.release();
        group_mask_ = num_groups - 1U;
        shift_ = new_shift;
        size_ = other.size_;
        max_size_ = max_size_for<Group>(num_groups);
    }

    TableCore(TableCore&& other) noexcept
        : groups_(std::exchange(other.groups_, nullptr)),
          group_mask_(std::exchange(other.group_mask_, 0U)),
          size_(std::exchange(other.size_, 0U)),
          max_size_(std::exchange(other.max_size_, 0U)),
          shift_(std::exchange(other.shift_, 0U)),
          hash_(std::move(other.hash_)),
          eq_(std::move(other.eq_)),
          alloc_(std::move(other.alloc_)) {}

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
            alloc_ = std::move(other.alloc_);
        }
        return *this;
    }

    ~TableCore() noexcept {
        if constexpr (Allocator::is_noop_deallocate && std::is_trivially_destructible_v<Key>
                      && (IS_SET || std::is_trivially_destructible_v<Value>)) {
            return;
        }
        destroy_and_deallocate();
    }

    void swap(TableCore& other) noexcept {
        using std::swap;
        swap(groups_, other.groups_);
        swap(group_mask_, other.group_mask_);
        swap(size_, other.size_);
        swap(max_size_, other.max_size_);
        swap(shift_, other.shift_);
        swap(hash_, other.hash_);
        swap(eq_, other.eq_);
        swap(alloc_, other.alloc_);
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
    [[nodiscard]] const Allocator& get_allocator() const noexcept { return alloc_; }

    [[nodiscard]] iterator begin() noexcept { return first_occupied<false>(); }
    [[nodiscard]] const_iterator begin() const noexcept { return first_occupied<true>(); }
    [[nodiscard]] const_iterator cbegin() const noexcept { return first_occupied<true>(); }
    [[nodiscard]] iterator end() noexcept { return iterator{}; }
    [[nodiscard]] const_iterator end() const noexcept { return const_iterator{}; }
    [[nodiscard]] const_iterator cend() const noexcept { return const_iterator{}; }

    template <typename Fn>
    void for_each(Fn&& fn) {
        if (groups_ == nullptr || size_ == 0U) {
            return;
        }
        const size_type num_groups = group_mask_ + 1U;
        for (size_type gi = 0; gi < num_groups; ++gi) {
            Group& g = groups_[gi];
            OccMask occ = g.match_occupied();
            if constexpr (Group::IS_EXACT_MATCH) {
                if (occ.raw() == Group::KeyBlock::ALL_SLOTS_CANONICAL) {
                    for (size_type s = 0; s < Group::SLOTS; ++s) {
                        if constexpr (IS_SET) {
                            fn(g.key_at(s));
                        } else {
                            fn(g.key_at(s), g.value_at(s));
                        }
                    }
                    continue;
                }
            }
            while (occ.any()) {
                const auto slot = static_cast<size_type>(occ.pop_first());
                if constexpr (IS_SET) {
                    fn(g.key_at(slot));
                } else {
                    fn(g.key_at(slot), g.value_at(slot));
                }
            }
        }
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        if (groups_ == nullptr || size_ == 0U) {
            return;
        }
        const size_type num_groups = group_mask_ + 1U;
        for (size_type gi = 0; gi < num_groups; ++gi) {
            const Group& g = groups_[gi];
            OccMask occ = g.match_occupied();
            if constexpr (Group::IS_EXACT_MATCH) {
                if (occ.raw() == Group::KeyBlock::ALL_SLOTS_CANONICAL) {
                    for (size_type s = 0; s < Group::SLOTS; ++s) {
                        if constexpr (IS_SET) {
                            fn(g.key_at(s));
                        } else {
                            fn(g.key_at(s), g.value_at(s));
                        }
                    }
                    continue;
                }
            }
            while (occ.any()) {
                const auto slot = static_cast<size_type>(occ.pop_first());
                if constexpr (IS_SET) {
                    fn(g.key_at(slot));
                } else {
                    fn(g.key_at(slot), g.value_at(slot));
                }
            }
        }
    }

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
            rehash_groups(groups_needed_for<Group>(count));
        }
    }

    void rehash(size_type min_slots) {
        const size_type min_groups_for_size = size_ == 0U ? 0U : groups_needed_for<Group>(size_);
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
        const size_type minimal_groups = groups_needed_for<Group>(size_);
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
        const std::uint64_t h = mix_hash(hash_, key);
        const size_type g0 = primary_group(h);
        const Group& g = groups_[g0];
        if (try_match_group(g, key, h, [](std::uint32_t) noexcept {})) [[likely]] {
            return true;
        }
        if (!g.may_have_overflow(h)) [[likely]] {
            return false;
        }
        return find_overflow(key, h).first != nullptr;
    }

    template <typename Query>
    [[nodiscard]] size_type count(const Query& key) const {
        return contains(key) ? 1U : 0U;
    }

    // Deep single-pass batch primitive: consumes (index, key, value) immediately while the
    // 64B/128B group cache line is hot in L1D.
    template <typename Query, typename OnHit, typename OnMiss>
        requires(!IS_SET)
    void find_batch_each(std::span<const Query> keys, OnHit&& on_hit, OnMiss&& on_miss) {
        if (groups_ == nullptr) [[unlikely]] {
            for (size_type i = 0; i < keys.size(); ++i) {
                on_miss(i);
            }
            return;
        }
        run_batch_pipeline(
            keys,
            [&](size_type i, const Group* gp, std::uint32_t slot) {
                auto* mut_gp = const_cast<Group*>(gp);
                on_hit(i, mut_gp->key_at(slot), mut_gp->value_at(slot));
            },
            std::forward<OnMiss>(on_miss));
    }

    template <typename Query, typename OnHit, typename OnMiss>
        requires(!IS_SET)
    void find_batch_each(std::span<const Query> keys, OnHit&& on_hit, OnMiss&& on_miss) const {
        if (groups_ == nullptr) [[unlikely]] {
            for (size_type i = 0; i < keys.size(); ++i) {
                on_miss(i);
            }
            return;
        }
        run_batch_pipeline(
            keys,
            [&](size_type i, const Group* gp, std::uint32_t slot) {
                on_hit(i, gp->key_at(slot), gp->value_at(slot));
            },
            std::forward<OnMiss>(on_miss));
    }

    template <typename Query, typename ValuePtr>
        requires(!IS_SET && std::same_as<ValuePtr, const Value*>)
    void find_batch(std::span<const Query> keys, std::span<ValuePtr> out) const {
        if (keys.size() != out.size()) {
            throw std::invalid_argument("stria::find_batch: keys and out spans must match in size");
        }
        find_batch_each(
            keys,
            [&](size_type i, const Key&, const Value& v) noexcept { out[i] = &v; },
            [&](size_type i) noexcept { out[i] = nullptr; });
    }

    template <typename Query>
        requires(!IS_SET)
    void find_batch(std::span<const Query> keys, std::span<Value*> out) {
        if (keys.size() != out.size()) {
            throw std::invalid_argument("stria::find_batch: keys and out spans must match in size");
        }
        find_batch_each(
            keys,
            [&](size_type i, const Key&, Value& v) noexcept { out[i] = &v; },
            [&](size_type i) noexcept { out[i] = nullptr; });
    }

    template <typename Query>
    void contains_batch(std::span<const Query> keys, std::span<std::uint8_t> out) const {
        if (keys.size() != out.size()) {
            throw std::invalid_argument(
                "stria::contains_batch: keys and out spans must match in size");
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
        const std::uint64_t h = mix_hash(hash_, key);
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
            const OccMask empty_mask = home.match_empty();
            if (empty_mask.any()) [[likely]] {
                const std::uint32_t slot = empty_mask.first();
                home.emplace_at(slot, h, std::forward<KeyArg>(key),
                                std::forward<ValArgs>(val_args)...);
                ++size_;
                return {make_lazy_iter<false>(&home, slot), true};
            }
        }

        return try_emplace_slow(h, std::forward<KeyArg>(key), std::forward<ValArgs>(val_args)...);
    }

    template <typename Query>
    size_type erase_key(const Query& key) {
        if (groups_ == nullptr) [[unlikely]] {
            return 0U;
        }
        const std::uint64_t h = mix_hash(hash_, key);
        ProbeSeq seq(h, shift_, group_mask_);

        for (size_type probed = 0U; probed <= group_mask_; ++probed) {
            Group& g = groups_[seq.group_index()];
            std::uint32_t found = 0U;
            if (try_match_group(g, key, h, [&](std::uint32_t s) noexcept { found = s; })) [[likely]] {
                Prober::erase_slot_and_heal(groups_, group_mask_, shift_, h, seq.group_index(),
                                            found, seq.depth);
                --size_;
                return 1U;
            }
            if (!g.may_have_overflow(h)) [[likely]] {
                return 0U;
            }
            seq.advance();
        }
        return 0U;
    }

    iterator erase_pos(const_iterator pos) noexcept(
        std::is_nothrow_invocable_v<const Hash&, const Key&>) {
        const auto gi = static_cast<size_type>(pos.cur_ - groups_);
        const auto slot = static_cast<size_type>(pos.slot_);
        const std::uint64_t h = mix_hash(hash_, groups_[gi].key_at(slot));

        groups_[gi].erase_at(slot);
        --size_;
        Prober::heal_predecessors_to(groups_, group_mask_, shift_, h, gi);

        Group* const cur = groups_ + gi;
        Group* const end_ptr = groups_end();
        OccMask higher = cur->match_occupied().higher_than(pos.slot_);
        if (higher.any()) {
            const std::uint32_t next_slot = higher.pop_first();
            return iterator(cur, end_ptr, next_slot, higher.raw());
        }
        iterator next_it(cur, end_ptr, 0U, 0U);
        next_it.advance_slow();
        return next_it;
    }

private:
    void destroy_and_deallocate() noexcept {
        if (groups_ == nullptr) {
            return;
        }
        const size_type num_groups = group_mask_ + 1U;
        if constexpr (!std::is_trivially_destructible_v<Key>
                      || (!IS_SET && !std::is_trivially_destructible_v<Value>)) {
            for (size_type i = 0; i < num_groups; ++i) {
                groups_[i].destroy_all();
            }
        }
        if constexpr (!Allocator::is_noop_deallocate) {
            alloc_.deallocate_bytes(groups_, num_groups * sizeof(Group), alignof(Group));
        }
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

    [[nodiscard]] size_type primary_group(std::uint64_t h) const noexcept {
        return static_cast<size_type>(h >> shift_);
    }

    // Unified matching primitive for DirectSimdGroup and TagSimdGroup behind one match_key() contract.
    template <typename Query, typename OnHit>
    [[nodiscard]] bool try_match_group(const Group& g,
                                       const Query& key,
                                       std::uint64_t h,
                                       OnHit&& on_hit) const {
        if constexpr (Group::IS_EXACT_MATCH) {
            const auto mask = g.match_key(key, h);
            if (mask.any()) [[likely]] {
                on_hit(mask.first());
                return true;
            }
            return false;
        } else {
            auto mask = g.match_key(key, h);
            while (mask.any()) {
                const std::uint32_t slot = mask.pop_first();
                if (eq_(g.key_at(slot), key)) [[likely]] {
                    on_hit(slot);
                    return true;
                }
            }
            return false;
        }
    }

    template <typename KeyArg, typename... ValArgs>
    static std::pair<Group*, std::uint32_t> insert_unique_into(Group* base,
                                                               size_type mask,
                                                               std::uint32_t shift,
                                                               std::uint64_t h,
                                                               KeyArg&& key,
                                                               ValArgs&&... val_args) {
        const auto placed = Prober::find_empty_slot(base, mask, shift, h);
        base[placed.group_idx].emplace_at(placed.slot, h, std::forward<KeyArg>(key),
                                          std::forward<ValArgs>(val_args)...);
        if (placed.depth > 0U) {
            Prober::template update_predecessors<true>(base, mask, shift, h, placed.depth);
        }
        return {base + placed.group_idx, placed.slot};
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
    STRIA_NOINLINE std::pair<iterator, bool> try_emplace_slow(std::uint64_t h,
                                                              KeyArg&& key,
                                                              ValArgs&&... val_args) {
        ProbeSeq seq(h, shift_, group_mask_);
        size_type target_group = NPOS;
        std::uint32_t target_slot = 0U;
        size_type target_depth = 0U;

        if (const OccMask em0 = groups_[seq.group_index()].match_empty(); em0.any()) {
            target_group = seq.group_index();
            target_slot = em0.first();
            target_depth = 0U;
        }

        if (groups_[seq.group_index()].may_have_overflow(h)) {
            while (seq.depth < group_mask_) {
                seq.advance();
                Group& g = groups_[seq.group_index()];
                std::uint32_t found = 0U;
                if (try_match_group(g, key, h, [&](std::uint32_t s) noexcept { found = s; })) {
                    return {make_lazy_iter<false>(&g, found), false};
                }
                if (target_group == NPOS) {
                    if (const OccMask em = g.match_empty(); em.any()) {
                        target_group = seq.group_index();
                        target_slot = em.first();
                        target_depth = seq.depth;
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
            seq.advance();
            if (const OccMask em = groups_[seq.group_index()].match_empty(); em.any()) {
                target_group = seq.group_index();
                target_slot = em.first();
                target_depth = seq.depth;
            }
        }

        groups_[target_group].emplace_at(target_slot, h, std::forward<KeyArg>(key),
                                         std::forward<ValArgs>(val_args)...);
        if (target_depth > 0U) {
            Prober::template update_predecessors<true>(groups_, group_mask_, shift_, h,
                                                       target_depth);
        }
        ++size_;
        return {make_lazy_iter<false>(&groups_[target_group], target_slot), true};
    }

    STRIA_NOINLINE void rehash_groups(size_type new_num_groups) {
        GroupAllocation<Group, Allocator> alloc_guard(alloc_, new_num_groups);
        const size_type new_mask = new_num_groups - 1U;
        const std::uint32_t new_shift = shift_for(new_num_groups);

        if (groups_ != nullptr && size_ > 0U) {
            const size_type old_num_groups = group_mask_ + 1U;
            for (size_type gi = 0; gi < old_num_groups; ++gi) {
                Group& src = groups_[gi];
                OccMask occ = src.match_occupied();
                while (occ.any()) {
                    const auto slot = static_cast<size_type>(occ.pop_first());
                    const std::uint64_t h = mix_hash(hash_, src.key_at(slot));
                    if constexpr (IS_SET) {
                        insert_unique_into(alloc_guard.ptr, new_mask, new_shift, h,
                                           std::move_if_noexcept(const_cast<Key&>(src.key_at(slot))));
                    } else {
                        insert_unique_into(alloc_guard.ptr, new_mask, new_shift, h,
                                           std::move_if_noexcept(const_cast<Key&>(src.key_at(slot))),
                                           std::move_if_noexcept(src.value_at(slot)));
                    }
                }
            }
        }

        Group* const old_groups = groups_;
        const size_type old_count = group_count();
        groups_ = alloc_guard.release();
        group_mask_ = new_mask;
        shift_ = new_shift;
        max_size_ = max_size_for<Group>(new_num_groups);

        if (old_groups != nullptr) {
            if constexpr (!std::is_trivially_destructible_v<Key>
                          || (!IS_SET && !std::is_trivially_destructible_v<Value>)) {
                for (size_type i = 0; i < old_count; ++i) {
                    old_groups[i].destroy_all();
                }
            }
            if constexpr (!Allocator::is_noop_deallocate) {
                alloc_.deallocate_bytes(old_groups, old_count * sizeof(Group), alignof(Group));
            }
        }
    }

    template <typename Query>
    [[nodiscard]] std::pair<const Group*, std::uint32_t> find_overflow(const Query& key,
                                                                       std::uint64_t h) const {
        ProbeSeq seq(h, shift_, group_mask_);
        for (size_type probed = 1U; probed <= group_mask_; ++probed) {
            seq.advance();
            const Group& g = groups_[seq.group_index()];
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
        const std::uint64_t h = mix_hash(hash_, key);
        const Group& g = groups_[primary_group(h)];
        std::uint32_t slot = 0U;
        if (try_match_group(g, key, h, [&](std::uint32_t s) noexcept { slot = s; })) [[likely]] {
            return make_lazy_iter<IsConst>(&g, slot);
        }
        if (!g.may_have_overflow(h)) [[likely]] {
            return Iterator<IsConst>{};
        }
        const auto [found_g, found_slot] = find_overflow(key, h);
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

        if constexpr (Group::IS_EXACT_MATCH) {
            // Slim 8B prefetch ring for DirectSimdGroup: match_key() ignores hash, so we only
            // recompute hash on the rare miss branch where the group has non-zero overflow.
            const Group* ring[WINDOW];
            const size_type prime = n < WINDOW ? n : WINDOW;
            for (size_type i = 0; i < prime; ++i) {
                const Group* const gp = &groups_[primary_group(mix_hash(hash_, keys[i]))];
                ring[i] = gp;
                prefetch_read(gp);
            }

            auto resolve = [&](size_type i, const Group* gp) {
                const auto mask = gp->match_key(keys[i], 0U);
                if (mask.any()) [[likely]] {
                    on_hit(i, gp, mask.first());
                    return;
                }
                if (!gp->has_any_overflow()) [[likely]] {
                    on_miss(i);
                    return;
                }
                const std::uint64_t h = mix_hash(hash_, keys[i]);
                if (!gp->may_have_overflow(h)) [[likely]] {
                    on_miss(i);
                    return;
                }
                const auto [fg, fslot] = find_overflow(keys[i], h);
                if (fg != nullptr) {
                    on_hit(i, fg, fslot);
                } else {
                    on_miss(i);
                }
            };

            const size_type main_end = n > WINDOW ? n - WINDOW : 0U;
            for (size_type i = 0; i < main_end; ++i) {
                const Group* const cur = ring[i & (WINDOW - 1U)];
                const Group* const ngp =
                    &groups_[primary_group(mix_hash(hash_, keys[i + WINDOW]))];
                ring[i & (WINDOW - 1U)] = ngp;
                prefetch_read(ngp);
                resolve(i, cur);
            }
            for (size_type i = main_end; i < n; ++i) {
                resolve(i, ring[i & (WINDOW - 1U)]);
            }
        } else {
            struct Pending {
                std::uint64_t hash;
                const Group* g_ptr;
            };
            Pending ring[WINDOW];
            const size_type prime = n < WINDOW ? n : WINDOW;
            for (size_type i = 0; i < prime; ++i) {
                const std::uint64_t h = mix_hash(hash_, keys[i]);
                const Group* const gp = &groups_[primary_group(h)];
                ring[i] = {h, gp};
                prefetch_read(gp);
            }

            auto resolve = [&](size_type i, const Pending& cur) {
                if (try_match_group(*cur.g_ptr, keys[i], cur.hash,
                                    [&](std::uint32_t s) { on_hit(i, cur.g_ptr, s); })) [[likely]] {
                    return;
                }
                if (!cur.g_ptr->may_have_overflow(cur.hash)) [[likely]] {
                    on_miss(i);
                    return;
                }
                const auto [fg, fslot] = find_overflow(keys[i], cur.hash);
                if (fg != nullptr) {
                    on_hit(i, fg, fslot);
                } else {
                    on_miss(i);
                }
            };

            const size_type main_end = n > WINDOW ? n - WINDOW : 0U;
            for (size_type i = 0; i < main_end; ++i) {
                const Pending cur = ring[i & (WINDOW - 1U)];
                const std::uint64_t nh = mix_hash(hash_, keys[i + WINDOW]);
                const Group* const ngp = &groups_[primary_group(nh)];
                ring[i & (WINDOW - 1U)] = {nh, ngp};
                prefetch_read(ngp);
                resolve(i, cur);
            }
            for (size_type i = main_end; i < n; ++i) {
                resolve(i, ring[i & (WINDOW - 1U)]);
            }
        }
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
            OccMask occ = cur->match_occupied();
            if (occ.any()) {
                const std::uint32_t slot = occ.pop_first();
                return Iterator<IsConst>(cur, end_ptr, slot, occ.raw());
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
    [[no_unique_address]] Allocator alloc_{};
};

}  // namespace stria::detail
