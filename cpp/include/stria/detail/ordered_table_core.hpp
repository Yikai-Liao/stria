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
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "stria/detail/group.hpp"
#include "stria/detail/probe_engine.hpp"
#include "stria/hash.hpp"

namespace stria::detail {

// Dense insertion-ordered hash table core backing stria::ordered_map.
// Combines:
//   1. Standard-layout JIT hot header (version_tag_ at offset 0, entries_ at offset 8).
//   2. Inline small-dict fast path (shift_ == 0, entry_cap_ <= 12): zero groups_ allocation,
//      single 16B SIMD TagHeader lookup inline in the object.
//   3. 64B power-of-2 IndexedTagGroup index (lsl #6 addressing, zero tombstones,
//      self-healing OverflowFilter via shared ProbeSeq / GroupProber).
//   4. Dense EntryLog with exact Python 3.7+ insertion order, trailing-hole rewind,
//      and order-preserving in-place compaction when dead holes reach 50%.
template <typename Key,
          typename Value,
          typename Hash,
          typename KeyEqual,
          ByteAllocator Allocator = AlignedHeapAllocator>
class OrderedTableCore {
public:
    using Group = IndexedTagGroup;
    using Prober = GroupProber<Group>;
    using size_type = std::size_t;
    static constexpr std::uint32_t SMALL_CAP = static_cast<std::uint32_t>(TagHeader::SLOTS);
    static constexpr std::uint32_t MAX_ENTRY_CAP =
        static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());

    struct Entry {
        Key key;
        Value value;

        template <typename KeyArg, typename... ValArgs>
        explicit Entry(KeyArg&& k, ValArgs&&... args)
            : key(std::forward<KeyArg>(k)), value(std::forward<ValArgs>(args)...) {}
    };

    using EntrySlot = SlotStorage<Entry>;

    // Standard-layout hot state guaranteeing stable JIT field offsets:
    //   offset 0: version_tag_ (uint64_t)
    //   offset 8: entries_     (EntrySlot*)
    struct JitState {
        std::uint64_t version_tag_ = 0U;
        EntrySlot* entries_ = nullptr;
        Group* groups_ = nullptr;
        size_type group_mask_ = 0U;
        std::uint32_t size_ = 0U;
        std::uint32_t tail_ = 0U;
        std::uint32_t entry_cap_ = 0U;
        std::uint32_t shift_ = 0U;
        std::uint64_t inline_live_ = 0U;
        std::uint64_t* live_words_ = nullptr;
        TagHeader small_hdr_;

        JitState() noexcept { small_hdr_.init_empty(); }
    };

    static_assert(std::is_standard_layout_v<JitState>,
                  "OrderedTableCore::JitState must remain standard-layout for JIT offsets");
    static_assert(offsetof(JitState, version_tag_) == 0U,
                  "version_tag_ must reside at offset 0 for JIT inline-cache guards");
    static_assert(offsetof(JitState, entries_) == 8U,
                  "entries_ must reside at offset 8 for JIT direct entry indexing");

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

    // Dense insertion-order forward iterator.
    // When the map has no erased holes (size_ == tail_), live_words_ is nullptr so operator++
    // reduces to a single ++idx_ with a predicted-not-taken null check.
    template <bool IsConst>
    class Iterator {
    public:
        using SlotPtr = std::conditional_t<IsConst, const EntrySlot*, EntrySlot*>;
        using difference_type = std::ptrdiff_t;
        using iterator_category = std::forward_iterator_tag;
        using iterator_concept = std::forward_iterator_tag;
        using reference = std::conditional_t<IsConst, ConstMapEntryRef, MapEntryRef>;
        using value_type = std::pair<const Key, Value>;

        Iterator() noexcept = default;
        Iterator(const Iterator&) noexcept = default;
        Iterator& operator=(const Iterator&) noexcept = default;

        Iterator(SlotPtr entries,
                 const std::uint64_t* live_words,
                 std::uint32_t idx,
                 std::uint32_t tail) noexcept
            : entries_(entries), live_words_(live_words), idx_(idx), tail_(tail) {}

        Iterator(const Iterator<false>& other) noexcept
            requires(IsConst)
            : entries_(other.entries_),
              live_words_(other.live_words_),
              idx_(other.idx_),
              tail_(other.tail_) {}

        [[nodiscard]] reference operator*() const noexcept {
            auto* e = entries_[idx_].ptr();
            if constexpr (IsConst) {
                return ConstMapEntryRef{e->key, e->value};
            } else {
                return MapEntryRef{e->key, e->value};
            }
        }

        [[nodiscard]] ArrowProxy<reference> operator->() const noexcept {
            return ArrowProxy<reference>{**this};
        }

        Iterator& operator++() noexcept {
            ++idx_;
            if (live_words_ != nullptr) [[unlikely]] {
                idx_ = next_live_index(live_words_, idx_, tail_);
            }
            return *this;
        }

        Iterator operator++(int) noexcept {
            Iterator copy = *this;
            ++(*this);
            return copy;
        }

        template <bool OtherConst>
        [[nodiscard]] bool operator==(const Iterator<OtherConst>& other) const noexcept {
            return idx_ == other.idx_;
        }

        [[nodiscard]] bool operator==(std::default_sentinel_t) const noexcept {
            return idx_ == tail_;
        }

        [[nodiscard]] std::int32_t entry_index() const noexcept {
            return static_cast<std::int32_t>(idx_);
        }

    private:
        friend class OrderedTableCore;
        template <bool>
        friend class Iterator;

        SlotPtr entries_ = nullptr;
        const std::uint64_t* live_words_ = nullptr;
        std::uint32_t idx_ = 0U;
        std::uint32_t tail_ = 0U;
    };

    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;

    OrderedTableCore() noexcept(std::is_nothrow_default_constructible_v<Hash>
                                && std::is_nothrow_default_constructible_v<KeyEqual>
                                && std::is_nothrow_default_constructible_v<Allocator>) = default;

    explicit OrderedTableCore(size_type expected_elements,
                              const Hash& hash = Hash{},
                              const KeyEqual& eq = KeyEqual{},
                              const Allocator& alloc = Allocator{})
        : hash_(hash), eq_(eq), alloc_(alloc) {
        if (expected_elements > 0U) {
            reserve(expected_elements);
        }
    }

    OrderedTableCore(const OrderedTableCore& other)
        : hash_(other.hash_), eq_(other.eq_), alloc_(other.alloc_) {
        if (other.state_.size_ == 0U) {
            return;
        }
        reserve(other.state_.size_);
        other.for_each([&](const Key& k, const Value& v) {
            const std::uint64_t h = mix_hash(hash_, k);
            append_unique_with_capacity(h, k, v);
        });
    }

    OrderedTableCore(OrderedTableCore&& other) noexcept
        : state_(other.state_),
          hash_(std::move(other.hash_)),
          eq_(std::move(other.eq_)),
          alloc_(std::move(other.alloc_)) {
        other.reset_moved_from();
    }

    OrderedTableCore& operator=(const OrderedTableCore& other) {
        if (this != &other) {
            OrderedTableCore copy(other);
            swap(copy);
        }
        return *this;
    }

    OrderedTableCore& operator=(OrderedTableCore&& other) noexcept {
        if (this != &other) {
            const std::uint64_t next_ver = state_.version_tag_ + 1U;
            destroy_and_deallocate();
            state_ = other.state_;
            state_.version_tag_ = next_ver;
            hash_ = std::move(other.hash_);
            eq_ = std::move(other.eq_);
            alloc_ = std::move(other.alloc_);
            other.reset_moved_from();
        }
        return *this;
    }

    ~OrderedTableCore() noexcept {
        if constexpr (Allocator::is_noop_deallocate && std::is_trivially_destructible_v<Key>
                      && std::is_trivially_destructible_v<Value>) {
            return;
        }
        destroy_and_deallocate();
    }

    void swap(OrderedTableCore& other) noexcept {
        using std::swap;
        swap(state_, other.state_);
        swap(hash_, other.hash_);
        swap(eq_, other.eq_);
        swap(alloc_, other.alloc_);
        ++state_.version_tag_;
        ++other.state_.version_tag_;
    }

    [[nodiscard]] bool empty() const noexcept { return state_.size_ == 0U; }
    [[nodiscard]] size_type size() const noexcept { return state_.size_; }
    [[nodiscard]] size_type capacity() const noexcept { return state_.entry_cap_; }
    [[nodiscard]] std::uint64_t version_tag() const noexcept { return state_.version_tag_; }
    [[nodiscard]] const Hash& hash_function() const noexcept { return hash_; }
    [[nodiscard]] const KeyEqual& key_eq() const noexcept { return eq_; }
    [[nodiscard]] const Allocator& get_allocator() const noexcept { return alloc_; }

    [[nodiscard]] size_type memory_usage_bytes() const noexcept {
        size_type total = 0U;
        if (state_.entries_ != nullptr) {
            total += entry_alloc_bytes(state_.entry_cap_);
        }
        if (state_.groups_ != nullptr) {
            total += (state_.group_mask_ + 1U) * sizeof(Group);
        }
        return total;
    }

    [[nodiscard]] Entry* entries_data() noexcept {
        return state_.entries_ == nullptr ? nullptr
                                          : reinterpret_cast<Entry*>(state_.entries_);
    }

    [[nodiscard]] const Entry* entries_data() const noexcept {
        return state_.entries_ == nullptr ? nullptr
                                          : reinterpret_cast<const Entry*>(state_.entries_);
    }

    [[nodiscard]] const Key& key_at_index(std::int32_t idx) const noexcept {
        return state_.entries_[static_cast<size_type>(idx)].ptr()->key;
    }

    [[nodiscard]] Value& value_at_index(std::int32_t idx) noexcept {
        return state_.entries_[static_cast<size_type>(idx)].ptr()->value;
    }

    [[nodiscard]] const Value& value_at_index(std::int32_t idx) const noexcept {
        return state_.entries_[static_cast<size_type>(idx)].ptr()->value;
    }

    template <typename Query>
    [[nodiscard]] std::uint64_t hash_key(const Query& key) const
        noexcept(std::is_nothrow_invocable_v<const Hash&, const Query&>) {
        return mix_hash(hash_, key);
    }

    [[nodiscard]] iterator begin() noexcept { return make_begin_iter<false>(); }
    [[nodiscard]] const_iterator begin() const noexcept { return make_begin_iter<true>(); }
    [[nodiscard]] const_iterator cbegin() const noexcept { return make_begin_iter<true>(); }
    [[nodiscard]] iterator end() noexcept {
        return iterator(state_.entries_, nullptr, state_.tail_, state_.tail_);
    }
    [[nodiscard]] const_iterator end() const noexcept {
        return const_iterator(state_.entries_, nullptr, state_.tail_, state_.tail_);
    }
    [[nodiscard]] const_iterator cend() const noexcept {
        return const_iterator(state_.entries_, nullptr, state_.tail_, state_.tail_);
    }

    template <typename Fn>
    void for_each(Fn&& fn) {
        if (state_.size_ == 0U) {
            return;
        }
        if (state_.size_ == state_.tail_) [[likely]] {
            for (std::uint32_t i = 0U; i < state_.tail_; ++i) {
                Entry* e = state_.entries_[i].ptr();
                fn(static_cast<const Key&>(e->key), e->value);
            }
            return;
        }
        const std::uint64_t* words = live_words_ptr();
        const std::uint32_t num_words = (state_.tail_ + 63U) >> 6U;
        for (std::uint32_t w = 0U; w < num_words; ++w) {
            std::uint64_t bits = words[w];
            const std::uint32_t base = w << 6U;
            while (bits != 0U) {
                const std::uint32_t idx = base + static_cast<std::uint32_t>(std::countr_zero(bits));
                Entry* e = state_.entries_[idx].ptr();
                fn(static_cast<const Key&>(e->key), e->value);
                bits &= bits - 1U;
            }
        }
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        if (state_.size_ == 0U) {
            return;
        }
        if (state_.size_ == state_.tail_) [[likely]] {
            for (std::uint32_t i = 0U; i < state_.tail_; ++i) {
                const Entry* e = state_.entries_[i].ptr();
                fn(e->key, e->value);
            }
            return;
        }
        const std::uint64_t* words = live_words_ptr();
        const std::uint32_t num_words = (state_.tail_ + 63U) >> 6U;
        for (std::uint32_t w = 0U; w < num_words; ++w) {
            std::uint64_t bits = words[w];
            const std::uint32_t base = w << 6U;
            while (bits != 0U) {
                const std::uint32_t idx = base + static_cast<std::uint32_t>(std::countr_zero(bits));
                const Entry* e = state_.entries_[idx].ptr();
                fn(e->key, e->value);
                bits &= bits - 1U;
            }
        }
    }

    void clear() noexcept {
        if (state_.size_ == 0U && state_.tail_ == 0U) {
            return;
        }
        destroy_live_entries();
        if (state_.shift_ == 0U) {
            state_.small_hdr_.init_empty();
        } else if (state_.groups_ != nullptr) {
            const size_type num_groups = state_.group_mask_ + 1U;
            for (size_type i = 0U; i < num_groups; ++i) {
                state_.groups_[i].destroy_all();
            }
        }
        clear_live_bits();
        state_.size_ = 0U;
        state_.tail_ = 0U;
        ++state_.version_tag_;
    }

    void reserve(size_type count) {
        if (count == 0U) {
            return;
        }
        if (count > MAX_ENTRY_CAP) {
            throw std::overflow_error("stria::ordered_map::reserve: capacity exceeds int32 range");
        }
        if (count <= SMALL_CAP && state_.shift_ == 0U) {
            if (state_.entry_cap_ == 0U) {
                allocate_small_entries();
                ++state_.version_tag_;
            }
            return;
        }
        if (count > state_.entry_cap_ || (count > SMALL_CAP && state_.shift_ == 0U)) {
            const size_type target_groups = groups_needed_for<Group>(count);
            rehash_and_compact(target_groups);
        }
    }

    void shrink_to_fit() {
        if (state_.size_ == 0U) {
            if (state_.entries_ != nullptr || state_.groups_ != nullptr) {
                destroy_and_deallocate();
                ++state_.version_tag_;
            }
            return;
        }
        if (state_.size_ <= SMALL_CAP) {
            if (state_.shift_ != 0U || state_.tail_ > state_.size_) {
                shrink_to_small();
            }
            return;
        }
        const size_type min_groups = groups_needed_for<Group>(state_.size_);
        if (min_groups < group_count() || state_.tail_ > state_.size_) {
            rehash_and_compact(min_groups);
        }
    }

    template <typename Query>
    [[nodiscard]] std::int32_t find_index_prehashed(const Query& key, std::uint64_t h) const {
        if (state_.size_ == 0U) [[unlikely]] {
            return -1;
        }
        if (state_.shift_ == 0U) {
            return find_index_small(key, h);
        }
        return find_index_indexed(key, h);
    }

    template <typename Query>
    [[nodiscard]] std::int32_t find_index(const Query& key) const {
        if (state_.size_ == 0U) [[unlikely]] {
            return -1;
        }
        return find_index_prehashed(key, mix_hash(hash_, key));
    }

    template <typename Query>
    [[nodiscard]] iterator find(const Query& key) {
        const std::int32_t idx = find_index(key);
        return idx < 0 ? end() : make_iter_at<false>(static_cast<std::uint32_t>(idx));
    }

    template <typename Query>
    [[nodiscard]] const_iterator find(const Query& key) const {
        const std::int32_t idx = find_index(key);
        return idx < 0 ? end() : make_iter_at<true>(static_cast<std::uint32_t>(idx));
    }

    template <typename Query>
    [[nodiscard]] bool contains(const Query& key) const {
        return find_index(key) >= 0;
    }

    template <typename Query>
    [[nodiscard]] size_type count(const Query& key) const {
        return contains(key) ? 1U : 0U;
    }

    template <typename KeyArg, typename... ValArgs>
    std::pair<std::int32_t, bool> try_emplace_index_prehashed(std::uint64_t h,
                                                              KeyArg&& key,
                                                              ValArgs&&... val_args) {
        if (state_.shift_ == 0U) {
            return try_emplace_small(h, std::forward<KeyArg>(key),
                                     std::forward<ValArgs>(val_args)...);
        }
        return try_emplace_indexed(h, std::forward<KeyArg>(key),
                                   std::forward<ValArgs>(val_args)...);
    }

    template <typename KeyArg, typename... ValArgs>
    std::pair<iterator, bool> try_emplace_impl(KeyArg&& key, ValArgs&&... val_args) {
        const std::uint64_t h = mix_hash(hash_, key);
        const auto [idx, inserted] = try_emplace_index_prehashed(
            h, std::forward<KeyArg>(key), std::forward<ValArgs>(val_args)...);
        return {make_iter_at<false>(static_cast<std::uint32_t>(idx)), inserted};
    }

    template <typename KeyArg, typename ValArg>
    std::pair<std::int32_t, bool> insert_or_assign_index(KeyArg&& key,
                                                         std::uint64_t h,
                                                         ValArg&& value) {
        auto [idx, inserted] =
            try_emplace_index_prehashed(h, std::forward<KeyArg>(key), std::forward<ValArg>(value));
        if (!inserted) {
            // Overwrite value in place: preserves insertion order and does NOT bump version_tag_.
            state_.entries_[static_cast<size_type>(idx)].ptr()->value =
                std::forward<ValArg>(value);
        }
        return {idx, inserted};
    }

    template <typename Query>
    size_type erase_key(const Query& key) {
        if (state_.size_ == 0U) [[unlikely]] {
            return 0U;
        }
        const std::uint64_t h = mix_hash(hash_, key);
        if (state_.shift_ == 0U) {
            const std::int32_t idx = find_index_small(key, h);
            if (idx < 0) {
                return 0U;
            }
            const auto uidx = static_cast<std::uint32_t>(idx);
            state_.small_hdr_.ctrl[uidx] = 0U;
            finish_erase_entry(uidx);
            return 1U;
        }

        ProbeSeq seq(h, state_.shift_, state_.group_mask_);
        for (size_type probed = 0U; probed <= state_.group_mask_; ++probed) {
            Group& g = state_.groups_[seq.group_index()];
            Tag16Mask mask = g.match_tag(h);
            while (mask.any()) {
                const std::uint32_t slot = mask.pop_first();
                const std::uint32_t entry_idx = g.entry_index_at(slot);
                if (eq_(state_.entries_[entry_idx].ptr()->key, key)) [[likely]] {
                    Prober::erase_slot_and_heal(state_.groups_, state_.group_mask_, state_.shift_,
                                                h, seq.group_index(), slot, seq.depth);
                    finish_erase_entry(entry_idx);
                    return 1U;
                }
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
        const std::uint32_t idx = pos.idx_;
        if (state_.shift_ == 0U) {
            state_.small_hdr_.ctrl[idx] = 0U;
        } else {
            const std::uint64_t h = mix_hash(hash_, state_.entries_[idx].ptr()->key);
            ProbeSeq seq(h, state_.shift_, state_.group_mask_);
            for (size_type probed = 0U; probed <= state_.group_mask_; ++probed) {
                Group& g = state_.groups_[seq.group_index()];
                Tag16Mask mask = g.match_tag(h);
                bool erased = false;
                while (mask.any()) {
                    const std::uint32_t slot = mask.pop_first();
                    if (g.entry_index_at(slot) == idx) {
                        Prober::erase_slot_and_heal(state_.groups_, state_.group_mask_,
                                                    state_.shift_, h, seq.group_index(), slot,
                                                    seq.depth);
                        erased = true;
                        break;
                    }
                }
                if (erased) {
                    break;
                }
                seq.advance();
            }
        }
        finish_erase_entry(idx);
        const std::uint32_t next_idx =
            idx + 1U >= state_.tail_
                ? state_.tail_
                : (state_.size_ == state_.tail_
                       ? idx + 1U
                       : next_live_index(live_words_ptr(), idx + 1U, state_.tail_));
        return make_iter_at<false>(next_idx);
    }

private:
    static constexpr size_type align_up(size_type n, size_type align) noexcept {
        return (n + align - 1U) & ~(align - 1U);
    }

    static constexpr size_type entry_align() noexcept {
        return alignof(EntrySlot) > alignof(std::uint64_t) ? alignof(EntrySlot)
                                                           : alignof(std::uint64_t);
    }

    static constexpr size_type live_words_count(std::uint32_t cap) noexcept {
        return cap <= 64U ? 0U : (static_cast<size_type>(cap) + 63U) / 64U;
    }

    static constexpr size_type entry_live_offset(std::uint32_t cap) noexcept {
        return align_up(static_cast<size_type>(cap) * sizeof(EntrySlot), alignof(std::uint64_t));
    }

    static constexpr size_type entry_alloc_bytes(std::uint32_t cap) noexcept {
        const size_type words = live_words_count(cap);
        if (words == 0U) {
            return static_cast<size_type>(cap) * sizeof(EntrySlot);
        }
        return entry_live_offset(cap) + (words * sizeof(std::uint64_t));
    }

    // RAII guard for packed [EntrySlot[cap] | optional live_words[]] allocation.
    struct EntryBufferGuard {
        EntrySlot* entries = nullptr;
        std::uint64_t* live_words = nullptr;
        std::uint32_t cap = 0U;
        std::uint32_t constructed = 0U;
        Allocator* alloc = nullptr;

        EntryBufferGuard(Allocator& a, std::uint32_t entry_cap) : cap(entry_cap), alloc(&a) {
            const size_type bytes = entry_alloc_bytes(entry_cap);
            void* const raw = a.allocate_bytes(bytes, entry_align());
            entries = static_cast<EntrySlot*>(raw);
            const size_type words = live_words_count(entry_cap);
            if (words > 0U) {
                auto* const byte_base = static_cast<std::byte*>(raw);
                // Offset is aligned to alignof(std::uint64_t) via entry_live_offset().
                live_words = reinterpret_cast<std::uint64_t*>(byte_base + entry_live_offset(entry_cap));
                std::memset(live_words, 0, words * sizeof(std::uint64_t));
            }
        }

        EntryBufferGuard(const EntryBufferGuard&) = delete;
        EntryBufferGuard& operator=(const EntryBufferGuard&) = delete;

        ~EntryBufferGuard() noexcept {
            if (entries != nullptr) {
                if constexpr (!std::is_trivially_destructible_v<Entry>) {
                    for (std::uint32_t i = 0U; i < constructed; ++i) {
                        entries[i].destroy();
                    }
                }
                if constexpr (!Allocator::is_noop_deallocate) {
                    alloc->deallocate_bytes(entries, entry_alloc_bytes(cap), entry_align());
                }
            }
        }

        void release() noexcept {
            entries = nullptr;
            live_words = nullptr;
            constructed = 0U;
        }
    };

    [[nodiscard]] size_type group_count() const noexcept {
        return state_.groups_ == nullptr ? 0U : state_.group_mask_ + 1U;
    }

    [[nodiscard]] std::uint64_t* live_words_ptr() noexcept {
        return state_.entry_cap_ <= 64U ? &state_.inline_live_ : state_.live_words_;
    }

    [[nodiscard]] const std::uint64_t* live_words_ptr() const noexcept {
        return state_.entry_cap_ <= 64U ? &state_.inline_live_ : state_.live_words_;
    }

    [[nodiscard]] bool is_live(std::uint32_t idx) const noexcept {
        return ((live_words_ptr()[idx >> 6U] >> (idx & 63U)) & 1ULL) != 0ULL;
    }

    void set_live(std::uint32_t idx) noexcept {
        live_words_ptr()[idx >> 6U] |= (1ULL << (idx & 63U));
    }

    void clear_live(std::uint32_t idx) noexcept {
        live_words_ptr()[idx >> 6U] &= ~(1ULL << (idx & 63U));
    }

    void clear_live_bits() noexcept {
        state_.inline_live_ = 0U;
        if (state_.live_words_ != nullptr) {
            std::memset(state_.live_words_, 0,
                        live_words_count(state_.entry_cap_) * sizeof(std::uint64_t));
        }
    }

    static void fill_dense_live_bits(std::uint64_t* words,
                                     std::uint32_t count,
                                     std::uint32_t cap) noexcept {
        const size_type total_words = cap <= 64U ? 1U : live_words_count(cap);
        const std::uint32_t full_words = count >> 6U;
        const std::uint32_t rem_bits = count & 63U;
        for (std::uint32_t w = 0U; w < full_words; ++w) {
            words[w] = ~0ULL;
        }
        if (full_words < total_words) {
            words[full_words] = rem_bits == 0U ? 0ULL : ((1ULL << rem_bits) - 1ULL);
            for (size_type w = static_cast<size_type>(full_words) + 1U; w < total_words; ++w) {
                words[w] = 0ULL;
            }
        }
    }

    [[nodiscard]] static std::uint32_t next_live_index(const std::uint64_t* words,
                                                       std::uint32_t idx,
                                                       std::uint32_t tail) noexcept {
        while (idx < tail) {
            const std::uint32_t w = idx >> 6U;
            const std::uint64_t masked = words[w] >> (idx & 63U);
            if (masked != 0ULL) [[likely]] {
                return idx + static_cast<std::uint32_t>(std::countr_zero(masked));
            }
            idx = (w + 1U) << 6U;
        }
        return tail;
    }

    template <bool IsConst>
    [[nodiscard]] Iterator<IsConst> make_iter_at(std::uint32_t idx) const noexcept {
        using SlotPtr = std::conditional_t<IsConst, const EntrySlot*, EntrySlot*>;
        const std::uint64_t* live =
            (state_.size_ == state_.tail_) ? nullptr : live_words_ptr();
        return Iterator<IsConst>(const_cast<SlotPtr>(state_.entries_), live, idx, state_.tail_);
    }

    template <bool IsConst>
    [[nodiscard]] Iterator<IsConst> make_begin_iter() const noexcept {
        if (state_.size_ == 0U) {
            return Iterator<IsConst>(
                const_cast<std::conditional_t<IsConst, const EntrySlot*, EntrySlot*>>(
                    state_.entries_),
                nullptr, state_.tail_, state_.tail_);
        }
        if (state_.size_ == state_.tail_) [[likely]] {
            return make_iter_at<IsConst>(0U);
        }
        const std::uint32_t first = next_live_index(live_words_ptr(), 0U, state_.tail_);
        return make_iter_at<IsConst>(first);
    }

    void destroy_live_entries() noexcept {
        if constexpr (!std::is_trivially_destructible_v<Entry>) {
            if (state_.entries_ == nullptr || state_.size_ == 0U) {
                return;
            }
            if (state_.size_ == state_.tail_) {
                for (std::uint32_t i = 0U; i < state_.tail_; ++i) {
                    state_.entries_[i].destroy();
                }
            } else {
                const std::uint64_t* words = live_words_ptr();
                const std::uint32_t num_words = (state_.tail_ + 63U) >> 6U;
                for (std::uint32_t w = 0U; w < num_words; ++w) {
                    std::uint64_t bits = words[w];
                    const std::uint32_t base = w << 6U;
                    while (bits != 0U) {
                        const std::uint32_t idx =
                            base + static_cast<std::uint32_t>(std::countr_zero(bits));
                        state_.entries_[idx].destroy();
                        bits &= bits - 1U;
                    }
                }
            }
        }
    }

    void deallocate_buffers(EntrySlot* entries,
                            std::uint32_t entry_cap,
                            Group* groups,
                            size_type num_groups) noexcept {
        if constexpr (!Allocator::is_noop_deallocate) {
            if (entries != nullptr) {
                alloc_.deallocate_bytes(entries, entry_alloc_bytes(entry_cap), entry_align());
            }
            if (groups != nullptr) {
                alloc_.deallocate_bytes(groups, num_groups * sizeof(Group), alignof(Group));
            }
        }
    }

    void destroy_and_deallocate() noexcept {
        destroy_live_entries();
        deallocate_buffers(state_.entries_, state_.entry_cap_, state_.groups_, group_count());
        state_.entries_ = nullptr;
        state_.groups_ = nullptr;
        state_.group_mask_ = 0U;
        state_.size_ = 0U;
        state_.tail_ = 0U;
        state_.entry_cap_ = 0U;
        state_.shift_ = 0U;
        state_.inline_live_ = 0U;
        state_.live_words_ = nullptr;
        state_.small_hdr_.init_empty();
    }

    void reset_moved_from() noexcept {
        const std::uint64_t next_ver = state_.version_tag_ + 1U;
        state_ = JitState{};
        state_.version_tag_ = next_ver;
    }

    void allocate_small_entries() {
        EntryBufferGuard guard(alloc_, SMALL_CAP);
        state_.entries_ = guard.entries;
        state_.live_words_ = nullptr;
        state_.entry_cap_ = SMALL_CAP;
        state_.inline_live_ = 0U;
        state_.small_hdr_.init_empty();
        guard.release();
    }

    template <typename Query>
    [[nodiscard]] std::int32_t find_index_small(const Query& key, std::uint64_t h) const {
        Tag16Mask mask = state_.small_hdr_.match_tag(h);
        while (mask.any()) {
            const std::uint32_t slot = mask.pop_first();
            if (eq_(state_.entries_[slot].ptr()->key, key)) [[likely]] {
                return static_cast<std::int32_t>(slot);
            }
        }
        return -1;
    }

    template <typename Query>
    [[nodiscard]] std::int32_t find_index_indexed(const Query& key, std::uint64_t h) const {
        const Group& g0 = state_.groups_[static_cast<size_type>(h >> state_.shift_)];
        {
            Tag16Mask mask = g0.match_tag(h);
            while (mask.any()) {
                const std::uint32_t slot = mask.pop_first();
                const std::uint32_t idx = g0.entry_index_at(slot);
                if (eq_(state_.entries_[idx].ptr()->key, key)) [[likely]] {
                    return static_cast<std::int32_t>(idx);
                }
            }
            if (!g0.may_have_overflow(h)) [[likely]] {
                return -1;
            }
        }
        return find_index_overflow(key, h);
    }

    template <typename Query>
    [[nodiscard]] std::int32_t find_index_overflow(const Query& key, std::uint64_t h) const {
        ProbeSeq seq(h, state_.shift_, state_.group_mask_);
        for (size_type probed = 1U; probed <= state_.group_mask_; ++probed) {
            seq.advance();
            const Group& g = state_.groups_[seq.group_index()];
            Tag16Mask mask = g.match_tag(h);
            while (mask.any()) {
                const std::uint32_t slot = mask.pop_first();
                const std::uint32_t idx = g.entry_index_at(slot);
                if (eq_(state_.entries_[idx].ptr()->key, key)) [[likely]] {
                    return static_cast<std::int32_t>(idx);
                }
            }
            if (!g.may_have_overflow(h)) [[likely]] {
                return -1;
            }
        }
        return -1;
    }

    static void index_insert_unique(Group* base,
                                    size_type mask,
                                    std::uint32_t shift,
                                    std::uint64_t h,
                                    std::uint32_t entry_idx) noexcept {
        const auto placed = Prober::find_empty_slot(base, mask, shift, h);
        base[placed.group_idx].set_slot(placed.slot, h, entry_idx);
        if (placed.depth > 0U) {
            Prober::template update_predecessors<true>(base, mask, shift, h, placed.depth);
        }
    }

    template <typename KeyArg, typename... ValArgs>
    std::int32_t append_unique_with_capacity(std::uint64_t h,
                                             KeyArg&& key,
                                             ValArgs&&... val_args) {
        const std::uint32_t idx = state_.tail_;
        state_.entries_[idx].construct(std::forward<KeyArg>(key),
                                       std::forward<ValArgs>(val_args)...);
        if (state_.shift_ == 0U) {
            state_.small_hdr_.ctrl[idx] = TagHeader::encode_tag(h);
        } else {
            index_insert_unique(state_.groups_, state_.group_mask_, state_.shift_, h, idx);
        }
        set_live(idx);
        state_.tail_ = idx + 1U;
        ++state_.size_;
        ++state_.version_tag_;
        return static_cast<std::int32_t>(idx);
    }

    template <typename KeyArg, typename... ValArgs>
    std::pair<std::int32_t, bool> try_emplace_small(std::uint64_t h,
                                                    KeyArg&& key,
                                                    ValArgs&&... val_args) {
        if (state_.entry_cap_ == 0U) [[unlikely]] {
            allocate_small_entries();
            return {append_unique_with_capacity(h, std::forward<KeyArg>(key),
                                                std::forward<ValArgs>(val_args)...),
                    true};
        }
        const std::int32_t existing = find_index_small(key, h);
        if (existing >= 0) {
            return {existing, false};
        }
        if (state_.tail_ < SMALL_CAP) [[likely]] {
            return {append_unique_with_capacity(h, std::forward<KeyArg>(key),
                                                std::forward<ValArgs>(val_args)...),
                    true};
        }
        if (state_.size_ * 2U <= SMALL_CAP) {
            compact_small_in_place();
            return {append_unique_with_capacity(h, std::forward<KeyArg>(key),
                                                std::forward<ValArgs>(val_args)...),
                    true};
        }
        // Promote smoothly from inline small-dict (<= 12) to 64B IndexedTagGroup array.
        rehash_and_compact(2U);
        return {append_unique_with_capacity(h, std::forward<KeyArg>(key),
                                            std::forward<ValArgs>(val_args)...),
                true};
    }

    template <typename KeyArg, typename... ValArgs>
    std::pair<std::int32_t, bool> try_emplace_indexed(std::uint64_t h,
                                                      KeyArg&& key,
                                                      ValArgs&&... val_args) {
        const size_type g0 = static_cast<size_type>(h >> state_.shift_);
        Group& home = state_.groups_[g0];
        {
            Tag16Mask mask = home.match_tag(h);
            while (mask.any()) {
                const std::uint32_t slot = mask.pop_first();
                const std::uint32_t idx = home.entry_index_at(slot);
                if (eq_(state_.entries_[idx].ptr()->key, key)) [[likely]] {
                    return {static_cast<std::int32_t>(idx), false};
                }
            }
        }

        if (!home.may_have_overflow(h)) [[likely]] {
            if (state_.tail_ >= state_.entry_cap_) [[unlikely]] {
                ensure_indexed_append_capacity();
                return {append_unique_with_capacity(h, std::forward<KeyArg>(key),
                                                    std::forward<ValArgs>(val_args)...),
                        true};
            }
            const Tag16Mask em = home.match_empty();
            if (em.any()) [[likely]] {
                const std::uint32_t slot = em.first();
                const std::uint32_t idx = state_.tail_;
                state_.entries_[idx].construct(std::forward<KeyArg>(key),
                                               std::forward<ValArgs>(val_args)...);
                home.set_slot(slot, h, idx);
                set_live(idx);
                state_.tail_ = idx + 1U;
                ++state_.size_;
                ++state_.version_tag_;
                return {static_cast<std::int32_t>(idx), true};
            }
        }

        return try_emplace_indexed_slow(h, std::forward<KeyArg>(key),
                                        std::forward<ValArgs>(val_args)...);
    }

    template <typename KeyArg, typename... ValArgs>
    STRIA_NOINLINE std::pair<std::int32_t, bool> try_emplace_indexed_slow(std::uint64_t h,
                                                                          KeyArg&& key,
                                                                          ValArgs&&... val_args) {
        constexpr size_type NPOS = std::numeric_limits<size_type>::max();
        ProbeSeq seq(h, state_.shift_, state_.group_mask_);
        size_type target_group = NPOS;
        std::uint32_t target_slot = 0U;
        size_type target_depth = 0U;

        if (const Tag16Mask em0 = state_.groups_[seq.group_index()].match_empty(); em0.any()) {
            target_group = seq.group_index();
            target_slot = em0.first();
            target_depth = 0U;
        }

        if (state_.groups_[seq.group_index()].may_have_overflow(h)) {
            while (seq.depth < state_.group_mask_) {
                seq.advance();
                Group& g = state_.groups_[seq.group_index()];
                Tag16Mask mask = g.match_tag(h);
                while (mask.any()) {
                    const std::uint32_t slot = mask.pop_first();
                    const std::uint32_t idx = g.entry_index_at(slot);
                    if (eq_(state_.entries_[idx].ptr()->key, key)) {
                        return {static_cast<std::int32_t>(idx), false};
                    }
                }
                if (target_group == NPOS) {
                    if (const Tag16Mask em = g.match_empty(); em.any()) {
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

        if (state_.tail_ >= state_.entry_cap_) [[unlikely]] {
            ensure_indexed_append_capacity();
            return {append_unique_with_capacity(h, std::forward<KeyArg>(key),
                                                std::forward<ValArgs>(val_args)...),
                    true};
        }

        while (target_group == NPOS) {
            seq.advance();
            if (const Tag16Mask em = state_.groups_[seq.group_index()].match_empty(); em.any()) {
                target_group = seq.group_index();
                target_slot = em.first();
                target_depth = seq.depth;
            }
        }

        const std::uint32_t idx = state_.tail_;
        state_.entries_[idx].construct(std::forward<KeyArg>(key),
                                       std::forward<ValArgs>(val_args)...);
        state_.groups_[target_group].set_slot(target_slot, h, idx);
        if (target_depth > 0U) {
            Prober::template update_predecessors<true>(state_.groups_, state_.group_mask_,
                                                       state_.shift_, h, target_depth);
        }
        set_live(idx);
        state_.tail_ = idx + 1U;
        ++state_.size_;
        ++state_.version_tag_;
        return {static_cast<std::int32_t>(idx), true};
    }

    void finish_erase_entry(std::uint32_t idx) noexcept {
        state_.entries_[idx].destroy();
        clear_live(idx);
        --state_.size_;
        while (state_.tail_ > 0U && !is_live(state_.tail_ - 1U)) {
            --state_.tail_;
        }
        ++state_.version_tag_;
    }

    void ensure_indexed_append_capacity() {
        if (state_.size_ * 2U <= state_.entry_cap_) {
            compact_indexed_in_place();
        } else {
            rehash_and_compact((state_.group_mask_ + 1U) * 2U);
        }
    }

    // Order-preserving in-place compaction inside small-dict mode (zero heap allocation when
    // Key and Value are nothrow-movable).
    STRIA_NOINLINE void compact_small_in_place() {
        if constexpr (std::is_nothrow_move_constructible_v<Key>
                      && std::is_nothrow_move_constructible_v<Value>) {
            std::uint32_t dst = 0U;
            state_.small_hdr_.init_empty();
            for (std::uint32_t src = 0U; src < state_.tail_; ++src) {
                if (!is_live(src)) {
                    continue;
                }
                if (dst != src) {
                    Entry* e = state_.entries_[src].ptr();
                    state_.entries_[dst].construct(std::move(e->key), std::move(e->value));
                    state_.entries_[src].destroy();
                }
                const std::uint64_t h = mix_hash(hash_, state_.entries_[dst].ptr()->key);
                state_.small_hdr_.ctrl[dst] = TagHeader::encode_tag(h);
                ++dst;
            }
            state_.tail_ = dst;
            fill_dense_live_bits(&state_.inline_live_, dst, SMALL_CAP);
            ++state_.version_tag_;
        } else {
            shrink_to_small();
        }
    }

    // Order-preserving in-place compaction in indexed mode when dead holes >= 50%.
    STRIA_NOINLINE void compact_indexed_in_place() {
        if constexpr (std::is_nothrow_move_constructible_v<Key>
                      && std::is_nothrow_move_constructible_v<Value>) {
            const size_type num_groups = state_.group_mask_ + 1U;
            for (size_type gi = 0U; gi < num_groups; ++gi) {
                state_.groups_[gi].destroy_all();
            }
            const std::uint64_t* words = live_words_ptr();
            const std::uint32_t num_words = (state_.tail_ + 63U) >> 6U;
            std::uint32_t dst = 0U;
            for (std::uint32_t w = 0U; w < num_words; ++w) {
                std::uint64_t bits = words[w];
                const std::uint32_t base = w << 6U;
                while (bits != 0U) {
                    const std::uint32_t src =
                        base + static_cast<std::uint32_t>(std::countr_zero(bits));
                    if (dst != src) {
                        Entry* e = state_.entries_[src].ptr();
                        state_.entries_[dst].construct(std::move(e->key), std::move(e->value));
                        state_.entries_[src].destroy();
                    }
                    const std::uint64_t h = mix_hash(hash_, state_.entries_[dst].ptr()->key);
                    index_insert_unique(state_.groups_, state_.group_mask_, state_.shift_, h, dst);
                    ++dst;
                    bits &= bits - 1U;
                }
            }
            state_.tail_ = dst;
            fill_dense_live_bits(live_words_ptr(), dst, state_.entry_cap_);
            ++state_.version_tag_;
        } else {
            rehash_and_compact(group_count());
        }
    }

    STRIA_NOINLINE void shrink_to_small() {
        EntryBufferGuard new_entries(alloc_, SMALL_CAP);
        TagHeader new_hdr;
        new_hdr.init_empty();
        std::uint32_t dst = 0U;
        if (state_.size_ > 0U) {
            const std::uint64_t* words = live_words_ptr();
            const std::uint32_t num_words = (state_.tail_ + 63U) >> 6U;
            for (std::uint32_t w = 0U; w < num_words; ++w) {
                std::uint64_t bits = words[w];
                const std::uint32_t base = w << 6U;
                while (bits != 0U) {
                    const std::uint32_t src =
                        base + static_cast<std::uint32_t>(std::countr_zero(bits));
                    Entry* e = state_.entries_[src].ptr();
                    new_entries.entries[dst].construct(std::move_if_noexcept(e->key),
                                                       std::move_if_noexcept(e->value));
                    new_entries.constructed = dst + 1U;
                    const std::uint64_t h = mix_hash(hash_, new_entries.entries[dst].ptr()->key);
                    new_hdr.ctrl[dst] = TagHeader::encode_tag(h);
                    ++dst;
                    bits &= bits - 1U;
                }
            }
        }

        EntrySlot* old_entries = state_.entries_;
        const std::uint32_t old_cap = state_.entry_cap_;
        Group* old_groups = state_.groups_;
        const size_type old_groups_count = group_count();
        destroy_live_entries();

        state_.entries_ = new_entries.entries;
        state_.live_words_ = nullptr;
        state_.groups_ = nullptr;
        state_.group_mask_ = 0U;
        state_.entry_cap_ = SMALL_CAP;
        state_.shift_ = 0U;
        state_.tail_ = dst;
        state_.small_hdr_ = new_hdr;
        fill_dense_live_bits(&state_.inline_live_, dst, SMALL_CAP);
        ++state_.version_tag_;
        new_entries.release();

        deallocate_buffers(old_entries, old_cap, old_groups, old_groups_count);
    }

    STRIA_NOINLINE void rehash_and_compact(size_type new_num_groups) {
        const size_type cap_sz = max_size_for<Group>(new_num_groups);
        if (cap_sz > MAX_ENTRY_CAP) {
            throw std::overflow_error("stria::ordered_map: capacity exceeds int32 range");
        }
        const auto new_cap = static_cast<std::uint32_t>(cap_sz);
        GroupAllocation<Group, Allocator> new_groups(alloc_, new_num_groups);
        EntryBufferGuard new_entries(alloc_, new_cap);

        const size_type new_mask = new_num_groups - 1U;
        const std::uint32_t new_shift = shift_for(new_num_groups);
        std::uint32_t dst = 0U;

        if (state_.size_ > 0U) {
            const std::uint64_t* words = live_words_ptr();
            const std::uint32_t num_words = (state_.tail_ + 63U) >> 6U;
            for (std::uint32_t w = 0U; w < num_words; ++w) {
                std::uint64_t bits = words[w];
                const std::uint32_t base = w << 6U;
                while (bits != 0U) {
                    const std::uint32_t src =
                        base + static_cast<std::uint32_t>(std::countr_zero(bits));
                    Entry* e = state_.entries_[src].ptr();
                    new_entries.entries[dst].construct(std::move_if_noexcept(e->key),
                                                       std::move_if_noexcept(e->value));
                    new_entries.constructed = dst + 1U;
                    const std::uint64_t h = mix_hash(hash_, new_entries.entries[dst].ptr()->key);
                    index_insert_unique(new_groups.ptr, new_mask, new_shift, h, dst);
                    ++dst;
                    bits &= bits - 1U;
                }
            }
        }

        EntrySlot* old_entries = state_.entries_;
        const std::uint32_t old_cap = state_.entry_cap_;
        Group* old_groups = state_.groups_;
        const size_type old_groups_count = group_count();
        destroy_live_entries();

        state_.entries_ = new_entries.entries;
        state_.live_words_ = new_entries.live_words;
        state_.groups_ = new_groups.release();
        state_.group_mask_ = new_mask;
        state_.entry_cap_ = new_cap;
        state_.shift_ = new_shift;
        state_.tail_ = dst;
        state_.small_hdr_.init_empty();
        fill_dense_live_bits(live_words_ptr(), dst, new_cap);
        ++state_.version_tag_;
        new_entries.release();

        deallocate_buffers(old_entries, old_cap, old_groups, old_groups_count);
    }

    JitState state_{};
    [[no_unique_address]] Hash hash_{};
    [[no_unique_address]] KeyEqual eq_{};
    [[no_unique_address]] Allocator alloc_{};
};

}  // namespace stria::detail
