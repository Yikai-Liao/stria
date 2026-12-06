// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <cstdint>

namespace vectab::detail {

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
 * std::uint8_t
 *     Bitmask where bit ``i`` (0..7) is set iff lane ``i`` equals ``needle``.
 */
[[nodiscard]] std::uint8_t match_u64x8(const void* block_64b, std::uint64_t needle) noexcept;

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
 * std::uint16_t
 *     Bitmask where bit ``i`` (0..15) is set iff lane ``i`` equals ``needle``.
 */
[[nodiscard]] std::uint16_t match_u32x16(const void* block_64b, std::uint32_t needle) noexcept;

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
 * std::uint16_t
 *     Bitmask where bit ``i`` (0..15) is set iff ``ctrl_16b[i] == tag``.
 */
[[nodiscard]] std::uint16_t match_tag16(const std::uint8_t* ctrl_16b, std::uint8_t tag) noexcept;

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
 * std::uint16_t
 *     Bitmask where bit ``i`` (0..15) is set iff ``ctrl_16b[i] == 0``.
 */
[[nodiscard]] std::uint16_t match_empty16(const std::uint8_t* ctrl_16b) noexcept;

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
 * std::uint16_t
 *     Bitmask where bit ``i`` (0..15) is set iff ``(ctrl_16b[i] & 0x80) != 0``.
 */
[[nodiscard]] std::uint16_t match_occupied16(const std::uint8_t* ctrl_16b) noexcept;

}  // namespace vectab::detail
