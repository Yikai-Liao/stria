// SPDX-License-Identifier: BSD-2-Clause

#include "stria/detail/simd_ops.hpp"

#include <cstddef>
#include <cstdint>

#include <hwy/highway.h>

namespace stria::detail {

namespace hn = hwy::HWY_NAMESPACE;

namespace {

#if !HWY_HAVE_SCALABLE && HWY_MAX_BYTES == 16
// Pack 16 x 8-bit all-ones/all-zeros mask lanes into 16 x 4-bit canonical nibbles
// (bit 4*i set iff lane i is 0xFF) via a single narrowing shift (shrn.8b on ARM64 NEON).
[[maybe_unused]] [[nodiscard]] inline std::uint64_t pack_mask16_nibbles(
    hn::Vec<hn::FixedTag<std::uint8_t, 16>> mask_bytes) noexcept {
    const hn::FixedTag<std::uint16_t, 8> d16;
    const hn::FixedTag<std::uint8_t, 8> d8_half;
    const hn::FixedTag<std::uint64_t, 1> d64_half;
    const auto shifted = hn::ShiftRight<4>(hn::BitCast(d16, mask_bytes));
    const auto narrowed = hn::TruncateTo(d8_half, shifted);
    const std::uint64_t raw = hn::GetLane(hn::BitCast(d64_half, narrowed));
    return raw & 0x1111111111111111ULL;
}

// Pack 8 x 16-bit all-ones/all-zeros mask lanes into 8 x 4-bit canonical nibbles
// (bit 4*i set iff lane i is 0xFFFF) with zero constant-pool loads and zero addv/addp.
[[maybe_unused]] [[nodiscard]] inline std::uint32_t pack_mask8_nibbles(
    hn::Vec<hn::FixedTag<std::uint16_t, 8>> mask_u16) noexcept {
    const hn::FixedTag<std::uint8_t, 16> d8;
    const hn::FixedTag<std::uint16_t, 8> d16;
    const hn::FixedTag<std::uint8_t, 8> d8_half;
    const hn::FixedTag<std::uint32_t, 2> d32_half;
    const auto as_bytes = hn::BitCast(d8, mask_u16);
    const auto packed_bytes = hn::ConcatEven(d8, as_bytes, as_bytes);
    const auto shifted = hn::ShiftRight<4>(hn::BitCast(d16, packed_bytes));
    const auto narrowed = hn::TruncateTo(d8_half, shifted);
    const std::uint32_t raw = hn::GetLane(hn::BitCast(d32_half, narrowed));
    return raw & 0x11111111U;
}
#endif

[[maybe_unused]] [[nodiscard]] inline std::uint32_t store_mask_u16_bits(
    const std::uint8_t buf[2]) noexcept {
    return static_cast<std::uint32_t>(buf[0]) | (static_cast<std::uint32_t>(buf[1]) << 8U);
}

[[maybe_unused]] [[nodiscard]] inline Tag16Mask finish_tag16_from_dense(
    std::uint32_t dense_bits) noexcept {
    if constexpr (SIMD_MASK_SHIFT == 0U) {
        return Tag16Mask{dense_bits};
    } else {
        return Tag16Mask{expand_u16_to_u32_mask(static_cast<std::uint16_t>(dense_bits)).raw()};
    }
}

[[maybe_unused]] [[nodiscard]] inline U64x8Mask finish_u64x8_from_dense(
    std::uint32_t dense_bits) noexcept {
    if constexpr (SIMD_MASK_SHIFT == 0U) {
        return U64x8Mask{dense_bits};
    } else {
        return U64x8Mask{static_cast<std::uint32_t>(
            expand_u16_to_u32_mask(static_cast<std::uint16_t>(dense_bits)).raw())};
    }
}

}  // namespace

U64x8Mask match_u64x8(const void* block_64b, std::uint64_t needle) noexcept {
    // Load raw bytes and bit-cast in SIMD registers to stay strict-aliasing clean across
    // signed/unsigned 64-bit integers and pointer keys.
    const auto* bytes = static_cast<const std::uint8_t*>(block_64b);
#if !HWY_HAVE_SCALABLE && HWY_MAX_BYTES == 16
    const hn::FixedTag<std::uint64_t, 2> d64;
    const hn::FixedTag<std::uint32_t, 4> d32;
    const hn::FixedTag<std::uint16_t, 8> d16;
    const hn::FixedTag<std::uint8_t, 16> d8;
    const auto target = hn::Set(d64, needle);

    const auto v0 = hn::BitCast(d64, hn::LoadU(d8, bytes));
    const auto v1 = hn::BitCast(d64, hn::LoadU(d8, bytes + 16U));
    const auto v2 = hn::BitCast(d64, hn::LoadU(d8, bytes + 32U));
    const auto v3 = hn::BitCast(d64, hn::LoadU(d8, bytes + 48U));

    const auto m0 = hn::BitCast(d32, hn::VecFromMask(d64, hn::Eq(v0, target)));
    const auto m1 = hn::BitCast(d32, hn::VecFromMask(d64, hn::Eq(v1, target)));
    const auto m2 = hn::BitCast(d32, hn::VecFromMask(d64, hn::Eq(v2, target)));
    const auto m3 = hn::BitCast(d32, hn::VecFromMask(d64, hn::Eq(v3, target)));

    const auto p01 = hn::BitCast(d16, hn::ConcatEven(d32, m1, m0));
    const auto p23 = hn::BitCast(d16, hn::ConcatEven(d32, m3, m2));
    const auto p8 = hn::ConcatEven(d16, p23, p01);

    if constexpr (SIMD_MASK_SHIFT == 2U) {
        return U64x8Mask{pack_mask8_nibbles(p8)};
    } else {
        std::uint8_t mask_bits = 0;
        (void)hn::StoreMaskBits(d16, hn::MaskFromVec(p8), &mask_bits);
        return U64x8Mask{static_cast<std::uint32_t>(mask_bits)};
    }
#else
    const hn::CappedTag<std::uint64_t, 8> d64;
    const hn::Repartition<std::uint8_t, decltype(d64)> d8;
    const std::size_t step = hn::Lanes(d64);
    const auto target = hn::Set(d64, needle);

    std::uint32_t mask_bits = 0;
    for (std::size_t i = 0; i < 8U; i += step) {
        const auto raw = hn::LoadU(d8, bytes + (i * sizeof(std::uint64_t)));
        const auto lanes = hn::BitCast(d64, raw);
        std::uint8_t chunk = 0;
        (void)hn::StoreMaskBits(d64, hn::Eq(lanes, target), &chunk);
        mask_bits |= static_cast<std::uint32_t>(chunk) << i;
    }
    return finish_u64x8_from_dense(mask_bits);
#endif
}

U32x16Mask match_u32x16(const void* block_64b, std::uint32_t needle) noexcept {
    const auto* bytes = static_cast<const std::uint8_t*>(block_64b);
#if !HWY_HAVE_SCALABLE && HWY_MAX_BYTES == 16
    const hn::FixedTag<std::uint32_t, 4> d32;
    const hn::FixedTag<std::uint16_t, 8> d16;
    const hn::FixedTag<std::uint8_t, 16> d8;
    const auto target = hn::Set(d32, needle);

    const auto v0 = hn::BitCast(d32, hn::LoadU(d8, bytes));
    const auto v1 = hn::BitCast(d32, hn::LoadU(d8, bytes + 16U));
    const auto v2 = hn::BitCast(d32, hn::LoadU(d8, bytes + 32U));
    const auto v3 = hn::BitCast(d32, hn::LoadU(d8, bytes + 48U));

    const auto m0 = hn::BitCast(d16, hn::VecFromMask(d32, hn::Eq(v0, target)));
    const auto m1 = hn::BitCast(d16, hn::VecFromMask(d32, hn::Eq(v1, target)));
    const auto m2 = hn::BitCast(d16, hn::VecFromMask(d32, hn::Eq(v2, target)));
    const auto m3 = hn::BitCast(d16, hn::VecFromMask(d32, hn::Eq(v3, target)));

    const auto p01 = hn::BitCast(d8, hn::ConcatEven(d16, m1, m0));
    const auto p23 = hn::BitCast(d8, hn::ConcatEven(d16, m3, m2));
    const auto p16 = hn::ConcatEven(d8, p23, p01);

    if constexpr (SIMD_MASK_SHIFT == 2U) {
        return U32x16Mask{pack_mask16_nibbles(p16)};
    } else {
        std::uint8_t buf[2] = {0, 0};
        (void)hn::StoreMaskBits(d8, hn::MaskFromVec(p16), buf);
        return U32x16Mask{store_mask_u16_bits(buf)};
    }
#else
    const hn::CappedTag<std::uint32_t, 16> d32;
    const hn::Repartition<std::uint8_t, decltype(d32)> d8;
    const std::size_t step = hn::Lanes(d32);
    const auto target = hn::Set(d32, needle);

    std::uint32_t mask_bits = 0;
    for (std::size_t i = 0; i < 16U; i += step) {
        const auto raw = hn::LoadU(d8, bytes + (i * sizeof(std::uint32_t)));
        const auto lanes = hn::BitCast(d32, raw);
        std::uint8_t buf[2] = {0, 0};
        (void)hn::StoreMaskBits(d32, hn::Eq(lanes, target), buf);
        mask_bits |= store_mask_u16_bits(buf) << i;
    }
    return finish_tag16_from_dense(mask_bits);
#endif
}

Tag16Mask match_tag16(const std::uint8_t* ctrl_16b, std::uint8_t tag) noexcept {
#if !HWY_HAVE_SCALABLE && HWY_MAX_BYTES == 16
    if constexpr (SIMD_MASK_SHIFT == 2U) {
        const hn::FixedTag<std::uint8_t, 16> d8;
        const auto lanes = hn::LoadU(d8, ctrl_16b);
        const auto eq = hn::VecFromMask(d8, hn::Eq(lanes, hn::Set(d8, tag)));
        return Tag16Mask{pack_mask16_nibbles(eq)};
    }
#endif
    const hn::CappedTag<std::uint8_t, 16> d8;
    const std::size_t step = hn::Lanes(d8);
    const auto target = hn::Set(d8, tag);

    std::uint32_t mask_bits = 0;
    for (std::size_t i = 0; i < 16U; i += step) {
        const auto lanes = hn::LoadU(d8, ctrl_16b + i);
        std::uint8_t buf[2] = {0, 0};
        (void)hn::StoreMaskBits(d8, hn::Eq(lanes, target), buf);
        mask_bits |= store_mask_u16_bits(buf) << i;
    }
    return finish_tag16_from_dense(mask_bits);
}

Tag16Mask match_empty16(const std::uint8_t* ctrl_16b) noexcept {
#if !HWY_HAVE_SCALABLE && HWY_MAX_BYTES == 16
    if constexpr (SIMD_MASK_SHIFT == 2U) {
        const hn::FixedTag<std::uint8_t, 16> d8;
        const auto lanes = hn::LoadU(d8, ctrl_16b);
        const auto eq = hn::VecFromMask(d8, hn::Eq(lanes, hn::Zero(d8)));
        return Tag16Mask{pack_mask16_nibbles(eq)};
    }
#endif
    const hn::CappedTag<std::uint8_t, 16> d8;
    const std::size_t step = hn::Lanes(d8);
    const auto zero = hn::Zero(d8);

    std::uint32_t mask_bits = 0;
    for (std::size_t i = 0; i < 16U; i += step) {
        const auto lanes = hn::LoadU(d8, ctrl_16b + i);
        std::uint8_t buf[2] = {0, 0};
        (void)hn::StoreMaskBits(d8, hn::Eq(lanes, zero), buf);
        mask_bits |= store_mask_u16_bits(buf) << i;
    }
    return finish_tag16_from_dense(mask_bits);
}

Tag16Mask match_occupied16(const std::uint8_t* ctrl_16b) noexcept {
#if !HWY_HAVE_SCALABLE && HWY_MAX_BYTES == 16
    if constexpr (SIMD_MASK_SHIFT == 2U) {
        const hn::FixedTag<std::int8_t, 16> di8;
        const hn::FixedTag<std::uint8_t, 16> du8;
        const auto lanes = hn::BitCast(di8, hn::LoadU(du8, ctrl_16b));
        const auto lt = hn::BitCast(du8, hn::VecFromMask(di8, hn::Lt(lanes, hn::Zero(di8))));
        return Tag16Mask{pack_mask16_nibbles(lt)};
    }
#endif
    const hn::CappedTag<std::int8_t, 16> di8;
    const hn::Rebind<std::uint8_t, decltype(di8)> du8;
    const std::size_t step = hn::Lanes(di8);
    const auto zero = hn::Zero(di8);

    std::uint32_t mask_bits = 0;
    for (std::size_t i = 0; i < 16U; i += step) {
        const auto lanes = hn::BitCast(di8, hn::LoadU(du8, ctrl_16b + i));
        std::uint8_t buf[2] = {0, 0};
        (void)hn::StoreMaskBits(di8, hn::Lt(lanes, zero), buf);
        mask_bits |= store_mask_u16_bits(buf) << i;
    }
    return finish_tag16_from_dense(mask_bits);
}

}  // namespace stria::detail
