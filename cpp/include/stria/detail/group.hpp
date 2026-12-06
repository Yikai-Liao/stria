// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#include "stria/detail/simd_ops.hpp"

namespace stria::detail {

struct EmptyValue {};

// Aligned uninitialized byte storage enabling non-default-constructible and move-only types
// while keeping enclosing group structs trivially destructible and avoiding value-init zeroing.
template <typename T>
struct alignas(T) SlotStorage {
    std::byte raw[sizeof(T)];

    template <typename... Args>
    T* construct(Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) {
        // Alignment is guaranteed by alignas(T); lifetime starts via std::construct_at.
        return std::construct_at(reinterpret_cast<T*>(raw), std::forward<Args>(args)...);
    }

    void destroy() noexcept { std::destroy_at(ptr()); }

    [[nodiscard]] T* ptr() noexcept { return std::launder(reinterpret_cast<T*>(raw)); }

    [[nodiscard]] const T* ptr() const noexcept {
        return std::launder(reinterpret_cast<const T*>(raw));
    }
};

// Self-healing 32-bit counting overflow filter: 8 independent 4-bit saturating-safe counters.
// Values 0..14 track exact live overflowed keys for bucket b = (h >> 7) & 7; 15 pins as saturated.
struct OverflowFilter {
    std::uint32_t nibbles = 0;

    [[nodiscard]] static constexpr std::uint32_t bucket_shift(std::uint64_t hash) noexcept {
        return static_cast<std::uint32_t>(((hash >> 7U) & 7U) << 2U);
    }

    [[nodiscard]] bool has_any() const noexcept { return nibbles != 0U; }

    [[nodiscard]] bool may_have_overflow(std::uint64_t hash) const noexcept {
        const std::uint32_t shift = bucket_shift(hash);
        return ((nibbles >> shift) & 0xFU) != 0U;
    }

    void inc(std::uint64_t hash) noexcept {
        const std::uint32_t shift = bucket_shift(hash);
        const std::uint32_t count = (nibbles >> shift) & 0xFU;
        if (count < 15U) [[likely]] {
            nibbles += (1U << shift);
        }
    }

    void dec(std::uint64_t hash) noexcept {
        const std::uint32_t shift = bucket_shift(hash);
        const std::uint32_t count = (nibbles >> shift) & 0xFU;
        if (count > 0U && count < 15U) [[likely]] {
            nibbles -= (1U << shift);
        }
    }

    void clear() noexcept { nibbles = 0; }
};

static_assert(sizeof(OverflowFilter) == 4U);

// Shared 16-byte SIMD tag header used by TagSimdGroup, IndexedTagGroup, and small ordered_map.
// Layout: 12 control bytes (0x00 empty, 0x80 | h2 occupied) + 4-byte OverflowFilter.
struct alignas(16) TagHeader {
    static constexpr std::size_t SLOTS = 12U;
    static constexpr Tag16MaskBits SLOT_WINDOW_MASK = Tag16Mask::slot_window_mask<SLOTS>();

    std::uint8_t ctrl[SLOTS];
    OverflowFilter overflow;

    void init_empty() noexcept {
        std::memset(ctrl, 0, sizeof(ctrl));
        overflow.clear();
    }

    [[nodiscard]] static constexpr std::uint8_t encode_tag(std::uint64_t hash) noexcept {
        return static_cast<std::uint8_t>((hash & 0x7FU) | 0x80U);
    }

    [[nodiscard]] Tag16Mask match_tag(std::uint64_t hash) const noexcept {
        return match_tag16(ctrl, encode_tag(hash)) & SLOT_WINDOW_MASK;
    }

    [[nodiscard]] Tag16Mask match_occupied() const noexcept {
        return match_occupied16(ctrl) & SLOT_WINDOW_MASK;
    }

    [[nodiscard]] Tag16Mask match_empty() const noexcept {
        return match_empty16(ctrl) & SLOT_WINDOW_MASK;
    }
};

static_assert(sizeof(TagHeader) == 16U, "TagHeader must fit one 16B SIMD vector");

// Trait detecting standard key equality (required for bitwise direct-SIMD key matching).
template <typename KeyEqual, typename Key>
struct IsStandardEqual : std::false_type {};

template <typename Key>
struct IsStandardEqual<std::equal_to<void>, Key> : std::true_type {};

template <typename Key>
struct IsStandardEqual<std::equal_to<Key>, Key> : std::true_type {};

template <typename Key, typename KeyEqual>
concept DirectSimdEligible =
    IsStandardEqual<KeyEqual, Key>::value
    && ((std::is_integral_v<Key> && !std::same_as<Key, bool>
         && (sizeof(Key) == 4U || sizeof(Key) == 8U))
        || (std::is_pointer_v<Key> && sizeof(Key) == 8U));

template <typename V, std::size_t Slots>
struct ValueBlock {
    SlotStorage<V> values[Slots];

    [[nodiscard]] V& value_at(std::size_t slot) noexcept { return *values[slot].ptr(); }
    [[nodiscard]] const V& value_at(std::size_t slot) const noexcept { return *values[slot].ptr(); }
};

template <std::size_t Slots>
struct ValueBlock<EmptyValue, Slots> {};

template <typename Key, std::size_t KeyBytes = sizeof(Key)>
struct DirectKeyBlock;

// 64-byte cache-line key block for 64-bit keys (7 slots in lanes 0..6, metadata in lane 7).
// Lane 7 (bytes 56..63) has permanently 0 occupancy bits so SIMD lane index == slot index.
template <typename Key>
struct alignas(64) DirectKeyBlock<Key, 8U> {
    static constexpr std::size_t SLOTS = 7U;
    static constexpr std::uint32_t ALL_SLOTS_CANONICAL =
        U64x8Mask::canonical_slots_mask<SLOTS>();

    Key keys[SLOTS];
    std::uint32_t occupied_mask;
    OverflowFilter overflow;

    void init_empty() noexcept {
        occupied_mask = 0U;
        overflow.clear();
    }

    [[nodiscard]] U64x8Mask match_bits(std::uint64_t target_bits) const noexcept {
        return match_u64x8(this, target_bits) & occupied_mask;
    }

    [[nodiscard]] U64x8Mask match_occupied() const noexcept { return U64x8Mask{occupied_mask}; }

    [[nodiscard]] U64x8Mask match_empty() const noexcept {
        return U64x8Mask{ALL_SLOTS_CANONICAL ^ occupied_mask};
    }

    void mark_occupied(std::size_t slot) noexcept {
        occupied_mask |= U64x8Mask::bit_for(slot);
    }

    void mark_empty(std::size_t slot) noexcept {
        occupied_mask &= ~U64x8Mask::bit_for(slot);
    }
};

// 64-byte cache-line key block for 32-bit keys (14 slots in lanes 0..13, metadata in lanes 14..15).
// Lanes 14..15 (bytes 56..63) have permanently 0 occupancy bits so SIMD lane index == slot index.
template <typename Key>
struct alignas(64) DirectKeyBlock<Key, 4U> {
    static constexpr std::size_t SLOTS = 14U;
    static constexpr std::uint32_t FULL_SLOT_MASK = (1U << SLOTS) - 1U;
    static constexpr std::uint32_t ALL_SLOTS_CANONICAL = FULL_SLOT_MASK;
    using DenseMask = SimdMask<std::uint32_t, 0U>;

    Key keys[SLOTS];
    std::uint16_t occupied_bits;
    std::uint16_t reserved;
    OverflowFilter overflow;

    void init_empty() noexcept {
        occupied_bits = 0U;
        reserved = 0U;
        overflow.clear();
    }

    [[nodiscard]] U32x16Mask match_bits(std::uint32_t target_bits) const noexcept {
        return match_u32x16(this, target_bits) & expand_u16_to_u32_mask(occupied_bits);
    }

    [[nodiscard]] DenseMask match_occupied() const noexcept {
        return DenseMask{static_cast<std::uint32_t>(occupied_bits)};
    }

    [[nodiscard]] DenseMask match_empty() const noexcept {
        return DenseMask{FULL_SLOT_MASK & ~static_cast<std::uint32_t>(occupied_bits)};
    }

    void mark_occupied(std::size_t slot) noexcept {
        occupied_bits = static_cast<std::uint16_t>(occupied_bits | (1U << slot));
    }

    void mark_empty(std::size_t slot) noexcept {
        occupied_bits = static_cast<std::uint16_t>(occupied_bits & ~(1U << slot));
    }
};

// Cache-line direct-SIMD group for 64-bit (7 slots) and 32-bit (14 slots) keys.
// Metadata sits at offsets 56..63 (lane 7 for u64, lanes 14..15 for u32) with permanently 0
// occupancy bits, so lane indices map 1:1 to slot indices with zero offset adjustment.
template <typename Key, typename Value>
struct alignas(64) DirectSimdGroup {
    using KeyBlock = DirectKeyBlock<Key>;
    static constexpr std::size_t SLOTS = KeyBlock::SLOTS;
    static constexpr bool IS_EXACT_MATCH = true;
    static constexpr std::uint32_t LOAD_NUM = (sizeof(Key) == 8U) ? 7U : 9U;
    static constexpr std::uint32_t LOAD_DEN = (sizeof(Key) == 8U) ? 8U : 10U;
    using OccMask = decltype(std::declval<const KeyBlock&>().match_occupied());
    using KeyMatchMask = std::conditional_t<sizeof(Key) == 8U, U64x8Mask, U32x16Mask>;

    static_assert(sizeof(KeyBlock) == 64U, "DirectSimdGroup::KeyBlock must fit one 64B cache line");
    static_assert(offsetof(KeyBlock, overflow) == 60U, "OverflowFilter must reside at bytes 60..63");

    KeyBlock key_block;
    [[no_unique_address]] ValueBlock<Value, SLOTS> val_block;

    // Metadata-only initialization: leaves keys[] and val_block uninitialized (zero double-zeroing).
    DirectSimdGroup() noexcept { key_block.init_empty(); }

    template <typename KeyBitType>
    [[nodiscard]] static KeyBitType key_to_bits(Key key) noexcept {
        if constexpr (std::is_pointer_v<Key>) {
            return static_cast<KeyBitType>(reinterpret_cast<std::uintptr_t>(key));
        } else {
            return std::bit_cast<KeyBitType>(key);
        }
    }

    template <typename Query>
    [[nodiscard]] KeyMatchMask match_key(const Query& query, std::uint64_t /*hash*/) const noexcept {
        if constexpr (std::is_pointer_v<Key>) {
            const auto target_bits =
                static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(query));
            return key_block.match_bits(target_bits);
        } else {
            Key target{};
            if constexpr (std::same_as<std::remove_cvref_t<Query>, Key>) {
                target = query;
            } else if constexpr (std::is_integral_v<Key>
                                 && std::is_integral_v<std::remove_cvref_t<Query>>) {
                if (!std::in_range<Key>(query)) {
                    return KeyMatchMask{};
                }
                target = static_cast<Key>(query);
            } else {
                target = static_cast<Key>(query);
            }

            if constexpr (sizeof(Key) == 8U) {
                return key_block.match_bits(key_to_bits<std::uint64_t>(target));
            } else {
                return key_block.match_bits(key_to_bits<std::uint32_t>(target));
            }
        }
    }

    [[nodiscard]] OccMask match_occupied() const noexcept { return key_block.match_occupied(); }

    [[nodiscard]] OccMask match_empty() const noexcept { return key_block.match_empty(); }

    [[nodiscard]] bool has_any_overflow() const noexcept { return key_block.overflow.has_any(); }

    [[nodiscard]] bool may_have_overflow(std::uint64_t hash) const noexcept {
        return key_block.overflow.may_have_overflow(hash);
    }

    void inc_overflow(std::uint64_t hash) noexcept { key_block.overflow.inc(hash); }

    void dec_overflow(std::uint64_t hash) noexcept { key_block.overflow.dec(hash); }

    [[nodiscard]] const Key& key_at(std::size_t slot) const noexcept {
        return key_block.keys[slot];
    }

    [[nodiscard]] Value& value_at(std::size_t slot) noexcept
        requires(!std::same_as<Value, EmptyValue>)
    {
        return val_block.value_at(slot);
    }

    [[nodiscard]] const Value& value_at(std::size_t slot) const noexcept
        requires(!std::same_as<Value, EmptyValue>)
    {
        return val_block.value_at(slot);
    }

    template <typename KeyArg, typename... ValArgs>
    void emplace_at(std::size_t slot, std::uint64_t /*hash*/, KeyArg&& key_arg, ValArgs&&... val_args) {
        if constexpr (!std::same_as<Value, EmptyValue>) {
            val_block.values[slot].construct(std::forward<ValArgs>(val_args)...);
        }
        key_block.keys[slot] = static_cast<Key>(std::forward<KeyArg>(key_arg));
        key_block.mark_occupied(slot);
    }

    void erase_at(std::size_t slot) noexcept {
        if constexpr (!std::same_as<Value, EmptyValue>) {
            val_block.values[slot].destroy();
        }
        key_block.mark_empty(slot);
    }

    void destroy_all() noexcept {
        if constexpr (!std::same_as<Value, EmptyValue> && !std::is_trivially_destructible_v<Value>) {
            OccMask occ = match_occupied();
            while (occ.any()) {
                val_block.values[occ.pop_first()].destroy();
            }
        }
        key_block.init_empty();
    }
};

// Co-located Tag-SIMD group for arbitrary keys (std::string, structs, floats, custom KeyEqual).
// Header is exactly 16 bytes: 12 control tags (0x00 empty, 0x80 | h2 occupied) + 4B OverflowFilter.
template <typename Key, typename Value>
struct alignas(16) TagSimdGroup {
    static constexpr std::size_t SLOTS = TagHeader::SLOTS;
    static constexpr bool IS_EXACT_MATCH = false;
    static constexpr std::uint32_t LOAD_NUM = 9U;
    static constexpr std::uint32_t LOAD_DEN = 10U;
    using OccMask = Tag16Mask;
    using KeyMatchMask = Tag16Mask;

    struct MapEntry {
        Key key;
        Value value;

        template <typename KeyArg, typename... ValArgs>
        explicit MapEntry(KeyArg&& k, ValArgs&&... args)
            : key(std::forward<KeyArg>(k)), value(std::forward<ValArgs>(args)...) {}
    };

    struct SetEntry {
        Key key;

        template <typename KeyArg>
        explicit SetEntry(KeyArg&& k) : key(std::forward<KeyArg>(k)) {}
    };

    using Entry = std::conditional_t<std::same_as<Value, EmptyValue>, SetEntry, MapEntry>;

    TagHeader header;
    SlotStorage<Entry> slots[SLOTS];

    // Metadata-only initialization: zeroes only the 16-byte TagHeader, leaving slots[] uninitialized.
    TagSimdGroup() noexcept { header.init_empty(); }

    template <typename Query>
    [[nodiscard]] Tag16Mask match_key(const Query& /*query*/, std::uint64_t hash) const noexcept {
        return header.match_tag(hash);
    }

    [[nodiscard]] Tag16Mask match_occupied() const noexcept { return header.match_occupied(); }

    [[nodiscard]] Tag16Mask match_empty() const noexcept { return header.match_empty(); }

    [[nodiscard]] bool has_any_overflow() const noexcept { return header.overflow.has_any(); }

    [[nodiscard]] bool may_have_overflow(std::uint64_t hash) const noexcept {
        return header.overflow.may_have_overflow(hash);
    }

    void inc_overflow(std::uint64_t hash) noexcept { header.overflow.inc(hash); }

    void dec_overflow(std::uint64_t hash) noexcept { header.overflow.dec(hash); }

    [[nodiscard]] const Key& key_at(std::size_t slot) const noexcept {
        return slots[slot].ptr()->key;
    }

    [[nodiscard]] Value& value_at(std::size_t slot) noexcept
        requires(!std::same_as<Value, EmptyValue>)
    {
        return slots[slot].ptr()->value;
    }

    [[nodiscard]] const Value& value_at(std::size_t slot) const noexcept
        requires(!std::same_as<Value, EmptyValue>)
    {
        return slots[slot].ptr()->value;
    }

    template <typename KeyArg, typename... ValArgs>
    void emplace_at(std::size_t slot, std::uint64_t hash, KeyArg&& key_arg, ValArgs&&... val_args) {
        if constexpr (std::same_as<Value, EmptyValue>) {
            slots[slot].construct(std::forward<KeyArg>(key_arg));
        } else {
            slots[slot].construct(std::forward<KeyArg>(key_arg), std::forward<ValArgs>(val_args)...);
        }
        header.ctrl[slot] = TagHeader::encode_tag(hash);
    }

    void erase_at(std::size_t slot) noexcept {
        slots[slot].destroy();
        header.ctrl[slot] = 0U;
    }

    void destroy_all() noexcept {
        if constexpr (!std::is_trivially_destructible_v<Entry>) {
            Tag16Mask occ = match_occupied();
            while (occ.any()) {
                slots[occ.pop_first()].destroy();
            }
        }
        header.init_empty();
    }
};

// 64-byte power-of-2 index group for stria::ordered_map (lsl #6 addressing, zero tombstones).
// Shares TagHeader (12 control tags + 4B self-healing OverflowFilter) and stores 12 entry indices.
struct alignas(64) IndexedTagGroup {
    static constexpr std::size_t SLOTS = TagHeader::SLOTS;
    static constexpr bool IS_EXACT_MATCH = false;
    static constexpr std::uint32_t LOAD_NUM = 9U;
    static constexpr std::uint32_t LOAD_DEN = 10U;
    using OccMask = Tag16Mask;

    TagHeader header;
    std::uint32_t entry_idx[SLOTS];

    // Metadata-only initialization: zeroes only the 16-byte TagHeader.
    IndexedTagGroup() noexcept { header.init_empty(); }

    [[nodiscard]] Tag16Mask match_tag(std::uint64_t hash) const noexcept {
        return header.match_tag(hash);
    }

    [[nodiscard]] Tag16Mask match_occupied() const noexcept { return header.match_occupied(); }

    [[nodiscard]] Tag16Mask match_empty() const noexcept { return header.match_empty(); }

    [[nodiscard]] bool has_any_overflow() const noexcept { return header.overflow.has_any(); }

    [[nodiscard]] bool may_have_overflow(std::uint64_t hash) const noexcept {
        return header.overflow.may_have_overflow(hash);
    }

    void inc_overflow(std::uint64_t hash) noexcept { header.overflow.inc(hash); }

    void dec_overflow(std::uint64_t hash) noexcept { header.overflow.dec(hash); }

    [[nodiscard]] std::uint32_t entry_index_at(std::size_t slot) const noexcept {
        return entry_idx[slot];
    }

    void set_slot(std::size_t slot, std::uint64_t hash, std::uint32_t idx) noexcept {
        entry_idx[slot] = idx;
        header.ctrl[slot] = TagHeader::encode_tag(hash);
    }

    void erase_at(std::size_t slot) noexcept { header.ctrl[slot] = 0U; }

    void destroy_all() noexcept { header.init_empty(); }
};

static_assert(sizeof(IndexedTagGroup) == 64U, "IndexedTagGroup must be exactly 64 bytes (lsl #6)");
static_assert(alignof(IndexedTagGroup) == 64U, "IndexedTagGroup must be 64-byte cache-line aligned");

template <typename Key, typename Value, typename KeyEqual>
using SelectGroupLayout = std::conditional_t<DirectSimdEligible<Key, KeyEqual>,
                                             DirectSimdGroup<Key, Value>,
                                             TagSimdGroup<Key, Value>>;

}  // namespace stria::detail
