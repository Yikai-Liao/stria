// SPDX-License-Identifier: BSD-2-Clause

#include "vectab/detail/simd_ops.hpp"

#include <cstddef>
#include <cstdint>

#include <hwy/highway.h>

namespace vectab::detail {

namespace hn = hwy::HWY_NAMESPACE;

std::uint8_t match_u64x8(const void* block_64b, std::uint64_t needle) noexcept {
    // Load raw bytes and bit-cast in SIMD registers to stay strict-aliasing clean across
    // signed/unsigned 64-bit integers and pointer keys.
    const auto* bytes = static_cast<const std::uint8_t*>(block_64b);
    const hn::CappedTag<std::uint64_t, 8> d64;
    const hn::Repartition<std::uint8_t, decltype(d64)> d8;
    const std::size_t step = hn::Lanes(d64);
    const auto target = hn::Set(d64, needle);

    std::uint8_t mask_bits = 0;
    for (std::size_t i = 0; i < 8U; i += step) {
        const auto raw = hn::LoadU(d8, bytes + (i * sizeof(std::uint64_t)));
        const auto lanes = hn::BitCast(d64, raw);
        std::uint8_t chunk = 0;
        (void)hn::StoreMaskBits(d64, hn::Eq(lanes, target), &chunk);
        mask_bits = static_cast<std::uint8_t>(mask_bits | static_cast<std::uint8_t>(chunk << i));
    }
    return mask_bits;
}

std::uint16_t match_u32x16(const void* block_64b, std::uint32_t needle) noexcept {
    const auto* bytes = static_cast<const std::uint8_t*>(block_64b);
    const hn::CappedTag<std::uint32_t, 16> d32;
    const hn::Repartition<std::uint8_t, decltype(d32)> d8;
    const std::size_t step = hn::Lanes(d32);
    const auto target = hn::Set(d32, needle);

    std::uint16_t mask_bits = 0;
    for (std::size_t i = 0; i < 16U; i += step) {
        const auto raw = hn::LoadU(d8, bytes + (i * sizeof(std::uint32_t)));
        const auto lanes = hn::BitCast(d32, raw);
        std::uint8_t buf[2] = {0, 0};
        (void)hn::StoreMaskBits(d32, hn::Eq(lanes, target), buf);
        const auto chunk = static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(buf[0]) | (static_cast<std::uint16_t>(buf[1]) << 8U));
        mask_bits = static_cast<std::uint16_t>(mask_bits | static_cast<std::uint16_t>(chunk << i));
    }
    return mask_bits;
}

std::uint16_t match_tag16(const std::uint8_t* ctrl_16b, std::uint8_t tag) noexcept {
    const hn::CappedTag<std::uint8_t, 16> d8;
    const std::size_t step = hn::Lanes(d8);
    const auto target = hn::Set(d8, tag);

    std::uint16_t mask_bits = 0;
    for (std::size_t i = 0; i < 16U; i += step) {
        const auto lanes = hn::LoadU(d8, ctrl_16b + i);
        std::uint8_t buf[2] = {0, 0};
        (void)hn::StoreMaskBits(d8, hn::Eq(lanes, target), buf);
        const auto chunk = static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(buf[0]) | (static_cast<std::uint16_t>(buf[1]) << 8U));
        mask_bits = static_cast<std::uint16_t>(mask_bits | static_cast<std::uint16_t>(chunk << i));
    }
    return mask_bits;
}

std::uint16_t match_empty16(const std::uint8_t* ctrl_16b) noexcept {
    const hn::CappedTag<std::uint8_t, 16> d8;
    const std::size_t step = hn::Lanes(d8);
    const auto zero = hn::Zero(d8);

    std::uint16_t mask_bits = 0;
    for (std::size_t i = 0; i < 16U; i += step) {
        const auto lanes = hn::LoadU(d8, ctrl_16b + i);
        std::uint8_t buf[2] = {0, 0};
        (void)hn::StoreMaskBits(d8, hn::Eq(lanes, zero), buf);
        const auto chunk = static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(buf[0]) | (static_cast<std::uint16_t>(buf[1]) << 8U));
        mask_bits = static_cast<std::uint16_t>(mask_bits | static_cast<std::uint16_t>(chunk << i));
    }
    return mask_bits;
}

std::uint16_t match_occupied16(const std::uint8_t* ctrl_16b) noexcept {
    const hn::CappedTag<std::int8_t, 16> di8;
    const hn::Rebind<std::uint8_t, decltype(di8)> du8;
    const std::size_t step = hn::Lanes(di8);
    const auto zero = hn::Zero(di8);

    std::uint16_t mask_bits = 0;
    for (std::size_t i = 0; i < 16U; i += step) {
        const auto lanes = hn::BitCast(di8, hn::LoadU(du8, ctrl_16b + i));
        std::uint8_t buf[2] = {0, 0};
        (void)hn::StoreMaskBits(di8, hn::Lt(lanes, zero), buf);
        const auto chunk = static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(buf[0]) | (static_cast<std::uint16_t>(buf[1]) << 8U));
        mask_bits = static_cast<std::uint16_t>(mask_bits | static_cast<std::uint16_t>(chunk << i));
    }
    return mask_bits;
}

}  // namespace vectab::detail
