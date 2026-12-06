// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#include "vectab/detail/simd_ops.hpp"

namespace vectab::detail {

struct EmptyValue {};

// Aligned uninitialized byte storage enabling non-default-constructible and move-only types
// while keeping enclosing group structs trivially copyable and trivially destructible.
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

// Cache-line direct-SIMD group for 64-bit (7 slots) and 32-bit (14 slots) keys.
// KeyBlock is always exactly 64 bytes:
//   [0..7]   : meta (bits 0..15 = occupied_mask in SIMD lane positions, bits 32..63 = OverflowFilter)
//   [8..63]  : SLOTS contiguous keys (7 x 8B or 14 x 4B)
// Because meta sits in lane 0 (u64) or lanes 0..1 (u32) whose occupied bits are permanently 0,
// Highway SIMD matches keys directly with zero sentinel values and zero false positives.
template <typename Key, typename Value>
struct alignas(64) DirectSimdGroup {
    static constexpr std::size_t SLOTS = (sizeof(Key) == 8U) ? 7U : 14U;
    static constexpr std::uint32_t KEY_LANE_OFFSET = (sizeof(Key) == 8U) ? 1U : 2U;
    static constexpr std::uint32_t FULL_SLOT_MASK = (1U << SLOTS) - 1U;
    static constexpr bool IS_EXACT_MATCH = true;
    static constexpr std::uint32_t LOAD_NUM = (sizeof(Key) == 8U) ? 7U : 9U;
    static constexpr std::uint32_t LOAD_DEN = (sizeof(Key) == 8U) ? 8U : 10U;

    struct alignas(64) KeyBlock {
        std::uint16_t occupied_lane_mask = 0;
        std::uint16_t reserved = 0;
        OverflowFilter overflow{};
        Key keys[SLOTS]{};
    };

    static_assert(sizeof(KeyBlock) == 64U, "DirectSimdGroup::KeyBlock must fit one 64B cache line");

    KeyBlock key_block{};
    [[no_unique_address]] ValueBlock<Value, SLOTS> val_block{};

    template <typename KeyBitType>
    [[nodiscard]] static KeyBitType key_to_bits(Key key) noexcept {
        if constexpr (std::is_pointer_v<Key>) {
            return static_cast<KeyBitType>(reinterpret_cast<std::uintptr_t>(key));
        } else {
            return std::bit_cast<KeyBitType>(key);
        }
    }

    // Returns raw SIMD lane match bitmask (bits KEY_LANE_OFFSET..KEY_LANE_OFFSET+SLOTS-1).
    // Bit 0 (and bit 1 for u32) are permanently 0 via occupied_lane_mask.
    template <typename Query>
    [[nodiscard]] std::uint32_t match_key_lanes(const Query& query,
                                                std::uint64_t /*hash*/) const noexcept {
        if constexpr (std::is_pointer_v<Key>) {
            const auto target_bits =
                static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(query));
            const std::uint32_t eq_lanes =
                static_cast<std::uint32_t>(match_u64x8(&key_block, target_bits));
            return eq_lanes & static_cast<std::uint32_t>(key_block.occupied_lane_mask);
        } else {
            Key target{};
            if constexpr (std::same_as<std::remove_cvref_t<Query>, Key>) {
                target = query;
            } else if constexpr (std::is_integral_v<Key>
                                 && std::is_integral_v<std::remove_cvref_t<Query>>) {
                if (!std::in_range<Key>(query)) {
                    return 0U;
                }
                target = static_cast<Key>(query);
            } else {
                target = static_cast<Key>(query);
            }

            if constexpr (sizeof(Key) == 8U) {
                const std::uint32_t eq_lanes = static_cast<std::uint32_t>(
                    match_u64x8(&key_block, key_to_bits<std::uint64_t>(target)));
                return eq_lanes & static_cast<std::uint32_t>(key_block.occupied_lane_mask);
            } else {
                const std::uint32_t eq_lanes = static_cast<std::uint32_t>(
                    match_u32x16(&key_block, key_to_bits<std::uint32_t>(target)));
                return eq_lanes & static_cast<std::uint32_t>(key_block.occupied_lane_mask);
            }
        }
    }

    template <typename Query>
    [[nodiscard]] std::uint32_t match_key(const Query& query, std::uint64_t hash) const noexcept {
        return match_key_lanes(query, hash) >> KEY_LANE_OFFSET;
    }

    [[nodiscard]] std::uint32_t match_occupied() const noexcept {
        return static_cast<std::uint32_t>(key_block.occupied_lane_mask) >> KEY_LANE_OFFSET;
    }

    [[nodiscard]] std::uint32_t match_empty() const noexcept {
        return FULL_SLOT_MASK & ~match_occupied();
    }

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
        key_block.occupied_lane_mask = static_cast<std::uint16_t>(
            key_block.occupied_lane_mask | static_cast<std::uint16_t>(1U << (slot + KEY_LANE_OFFSET)));
    }

    void erase_at(std::size_t slot) noexcept {
        if constexpr (!std::same_as<Value, EmptyValue>) {
            val_block.values[slot].destroy();
        }
        key_block.occupied_lane_mask = static_cast<std::uint16_t>(
            key_block.occupied_lane_mask & ~static_cast<std::uint16_t>(1U << (slot + KEY_LANE_OFFSET)));
    }

    void destroy_all() noexcept {
        if constexpr (!std::same_as<Value, EmptyValue> && !std::is_trivially_destructible_v<Value>) {
            std::uint32_t occ = match_occupied();
            while (occ != 0U) {
                const auto slot = static_cast<std::size_t>(std::countr_zero(occ));
                val_block.values[slot].destroy();
                occ &= occ - 1U;
            }
        }
        key_block.occupied_lane_mask = 0;
        key_block.overflow.clear();
    }
};

// Co-located Tag-SIMD group for arbitrary keys (std::string, structs, floats, custom KeyEqual).
// Header is exactly 16 bytes: 12 control tags (0x00 empty, 0x80 | h2 occupied) + 4B OverflowFilter.
template <typename Key, typename Value>
struct alignas(16) TagSimdGroup {
    static constexpr std::size_t SLOTS = 12U;
    static constexpr std::uint32_t FULL_SLOT_MASK = (1U << SLOTS) - 1U;
    static constexpr bool IS_EXACT_MATCH = false;
    static constexpr std::uint32_t LOAD_NUM = 9U;
    static constexpr std::uint32_t LOAD_DEN = 10U;

    struct alignas(16) TagHeader {
        std::uint8_t ctrl[SLOTS]{};
        OverflowFilter overflow{};
    };

    static_assert(sizeof(TagHeader) == 16U, "TagSimdGroup::TagHeader must fit one 16B SIMD vector");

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

    TagHeader header{};
    SlotStorage<Entry> slots[SLOTS]{};

    [[nodiscard]] static constexpr std::uint8_t encode_tag(std::uint64_t hash) noexcept {
        return static_cast<std::uint8_t>((hash & 0x7FU) | 0x80U);
    }

    template <typename Query>
    [[nodiscard]] std::uint32_t match_key(const Query& /*query*/, std::uint64_t hash) const noexcept {
        return static_cast<std::uint32_t>(match_tag16(header.ctrl, encode_tag(hash)))
               & FULL_SLOT_MASK;
    }

    [[nodiscard]] std::uint32_t match_occupied() const noexcept {
        return static_cast<std::uint32_t>(match_occupied16(header.ctrl)) & FULL_SLOT_MASK;
    }

    [[nodiscard]] std::uint32_t match_empty() const noexcept {
        return static_cast<std::uint32_t>(match_empty16(header.ctrl)) & FULL_SLOT_MASK;
    }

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
        header.ctrl[slot] = encode_tag(hash);
    }

    void erase_at(std::size_t slot) noexcept {
        slots[slot].destroy();
        header.ctrl[slot] = 0U;
    }

    void destroy_all() noexcept {
        if constexpr (!std::is_trivially_destructible_v<Entry>) {
            std::uint32_t occ = match_occupied();
            while (occ != 0U) {
                const auto slot = static_cast<std::size_t>(std::countr_zero(occ));
                slots[slot].destroy();
                occ &= occ - 1U;
            }
        }
        for (std::size_t i = 0; i < SLOTS; ++i) {
            header.ctrl[i] = 0U;
        }
        header.overflow.clear();
    }
};

template <typename Key, typename Value, typename KeyEqual>
using SelectGroupLayout = std::conditional_t<DirectSimdEligible<Key, KeyEqual>,
                                             DirectSimdGroup<Key, Value>,
                                             TagSimdGroup<Key, Value>>;

}  // namespace vectab::detail
