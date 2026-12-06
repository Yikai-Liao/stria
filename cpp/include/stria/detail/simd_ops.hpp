// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>

namespace stria::detail {

// Target-native SIMD lane mask spacing:
// - ARM64 NEON (fixed 128-bit): 4 bits per lane (Shift = 2) packed via single narrowing shift,
//   eliminating constant-pool weight tables and horizontal addv/addp reductions.
// - x86_64 SSE2/AVX2/AVX-512, ARM64 SVE, WASM, scalar: 1 bit per lane (Shift = 0).
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__ARM_FEATURE_SVE)
#define STRIA_SIMD_MASK_SHIFT 2
inline constexpr std::uint32_t SIMD_MASK_SHIFT = 2U;
using Tag16MaskBits = std::uint64_t;
using U32x16MaskBits = std::uint64_t;
using U64x8MaskBits = std::uint32_t;
#else
#define STRIA_SIMD_MASK_SHIFT 0
inline constexpr std::uint32_t SIMD_MASK_SHIFT = 0U;
using Tag16MaskBits = std::uint32_t;
using U32x16MaskBits = std::uint32_t;
using U64x8MaskBits = std::uint32_t;
#endif

/**
 * Target-adaptive canonical SIMD match mask with ``1 << Shift`` bits per lane.
 *
 * Parameters
 * ----------
 * Bits : std::unsigned_integral
 *     Underlying unsigned integer carrying packed lane bits.
 * Shift : std::uint32_t
 *     Log2 of bits per lane (``0`` for 1-bit movemask, ``2`` for 4-bit NEON nibbles).
 *
 * Notes
 * -----
 * Every matching lane occupies a single canonical bit at position ``lane << Shift``,
 * enabling uniform ``bits & (bits - 1)`` iteration, ``std::popcount``, and
 * ``std::countr_zero(bits) >> Shift`` lane extraction across all ISAs with zero
 * third-party SIMD headers in ``cpp/include/``.
 */
template <std::unsigned_integral Bits, std::uint32_t Shift>
class SimdMask {
public:
    using bits_type = Bits;
    static constexpr std::uint32_t SHIFT = Shift;

    constexpr SimdMask() noexcept = default;
    constexpr explicit SimdMask(Bits bits) noexcept : bits_(bits) {}

    [[nodiscard]] constexpr Bits raw() const noexcept { return bits_; }
    [[nodiscard]] constexpr bool any() const noexcept { return bits_ != Bits{0}; }
    [[nodiscard]] constexpr bool empty() const noexcept { return bits_ == Bits{0}; }

    [[nodiscard]] constexpr std::uint32_t first() const noexcept {
        return static_cast<std::uint32_t>(std::countr_zero(bits_)) >> Shift;
    }

    constexpr std::uint32_t pop_first() noexcept {
        const std::uint32_t lane = first();
        bits_ = static_cast<Bits>(bits_ & static_cast<Bits>(bits_ - Bits{1}));
        return lane;
    }

    [[nodiscard]] constexpr std::uint32_t count() const noexcept {
        return static_cast<std::uint32_t>(std::popcount(bits_));
    }

    [[nodiscard]] static constexpr Bits bit_for(std::size_t slot) noexcept {
        return static_cast<Bits>(Bits{1} << (static_cast<unsigned>(slot) << Shift));
    }

    template <std::size_t Slots>
    [[nodiscard]] static constexpr Bits canonical_slots_mask() noexcept {
        Bits mask = 0;
        for (std::size_t i = 0; i < Slots; ++i) {
            mask = static_cast<Bits>(mask | bit_for(i));
        }
        return mask;
    }

    template <std::size_t Slots>
    [[nodiscard]] static constexpr Bits slot_window_mask() noexcept {
        constexpr unsigned TOTAL_BITS = static_cast<unsigned>(Slots) << Shift;
        if constexpr (TOTAL_BITS >= sizeof(Bits) * 8U) {
            return static_cast<Bits>(~Bits{0});
        } else {
            return static_cast<Bits>((Bits{1} << TOTAL_BITS) - Bits{1});
        }
    }

    [[nodiscard]] constexpr SimdMask operator&(SimdMask other) const noexcept {
        return SimdMask{static_cast<Bits>(bits_ & other.bits_)};
    }

    [[nodiscard]] constexpr SimdMask operator&(Bits mask_bits) const noexcept {
        return SimdMask{static_cast<Bits>(bits_ & mask_bits)};
    }

    [[nodiscard]] constexpr SimdMask higher_than(std::uint32_t slot) const noexcept {
        const unsigned bit_pos = slot << Shift;
        const Bits one = static_cast<Bits>(Bits{1} << bit_pos);
        const Bits clear_up_to = static_cast<Bits>(one | static_cast<Bits>(one - Bits{1}));
        return SimdMask{static_cast<Bits>(bits_ & static_cast<Bits>(~clear_up_to))};
    }

private:
    Bits bits_ = 0;
};

using Tag16Mask = SimdMask<Tag16MaskBits, SIMD_MASK_SHIFT>;
using U32x16Mask = SimdMask<U32x16MaskBits, SIMD_MASK_SHIFT>;
using U64x8Mask = SimdMask<U64x8MaskBits, SIMD_MASK_SHIFT>;

// Expand a 16-bit dense lane mask (bits 0..15) into canonical U32x16Mask lane positions.
[[nodiscard]] constexpr U32x16Mask expand_u16_to_u32_mask(std::uint16_t dense_bits) noexcept {
#if STRIA_SIMD_MASK_SHIFT == 0
    return U32x16Mask{static_cast<U32x16MaskBits>(dense_bits)};
#else
    std::uint64_t w = dense_bits;
    w = (w | (w << 24U)) & 0x000000FF000000FFULL;
    w = (w | (w << 12U)) & 0x000F000F000F000FULL;
    w = (w | (w << 6U)) & 0x0303030303030303ULL;
    w = (w | (w << 3U)) & 0x1111111111111111ULL;
    return U32x16Mask{w};
#endif
}

/**
 * Compare 8 contiguous 64-bit lanes against ``needle`` using Google Highway SIMD.
 *
 * Parameters
 * ----------
 * block_64b : const void*
 *     Pointer to a 64-byte block containing 8 x 64-bit lanes.
 * needle : std::uint64_t
 *     Target 64-bit bit pattern to match.
 *
 * Returns
 * -------
 * U64x8Mask
 *     Canonical lane mask with lane ``i`` (0..7) set iff lane ``i`` equals ``needle``.
 */
[[nodiscard]] U64x8Mask match_u64x8(const void* block_64b, std::uint64_t needle) noexcept;

/**
 * Compare 16 contiguous 32-bit lanes against ``needle`` using Google Highway SIMD.
 *
 * Parameters
 * ----------
 * block_64b : const void*
 *     Pointer to a 64-byte block containing 16 x 32-bit lanes.
 * needle : std::uint32_t
 *     Target 32-bit bit pattern to match.
 *
 * Returns
 * -------
 * U32x16Mask
 *     Canonical lane mask with lane ``i`` (0..15) set iff lane ``i`` equals ``needle``.
 */
[[nodiscard]] U32x16Mask match_u32x16(const void* block_64b, std::uint32_t needle) noexcept;

/**
 * Compare 16 contiguous control bytes against ``tag`` using Google Highway SIMD.
 *
 * Parameters
 * ----------
 * ctrl_16b : const std::uint8_t*
 *     Pointer to 16 control bytes.
 * tag : std::uint8_t
 *     Encoded occupied tag byte (``0x80 | h2``).
 *
 * Returns
 * -------
 * Tag16Mask
 *     Canonical lane mask with lane ``i`` (0..15) set iff ``ctrl_16b[i] == tag``.
 */
[[nodiscard]] Tag16Mask match_tag16(const std::uint8_t* ctrl_16b, std::uint8_t tag) noexcept;

/**
 * Find empty control bytes (``0x00``) in a 16-byte header using Google Highway SIMD.
 *
 * Parameters
 * ----------
 * ctrl_16b : const std::uint8_t*
 *     Pointer to 16 control bytes.
 *
 * Returns
 * -------
 * Tag16Mask
 *     Canonical lane mask with lane ``i`` (0..15) set iff ``ctrl_16b[i] == 0``.
 */
[[nodiscard]] Tag16Mask match_empty16(const std::uint8_t* ctrl_16b) noexcept;

/**
 * Find occupied control bytes (MSB set, ``>= 0x80``) in a 16-byte header using Highway SIMD.
 *
 * Parameters
 * ----------
 * ctrl_16b : const std::uint8_t*
 *     Pointer to 16 control bytes.
 *
 * Returns
 * -------
 * Tag16Mask
 *     Canonical lane mask with lane ``i`` (0..15) set iff ``(ctrl_16b[i] & 0x80) != 0``.
 */
[[nodiscard]] Tag16Mask match_occupied16(const std::uint8_t* ctrl_16b) noexcept;

}  // namespace stria::detail
