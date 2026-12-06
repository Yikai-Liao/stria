// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace stria {

namespace detail {

#if defined(__clang__) || defined(__GNUC__)
#define STRIA_HASH_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define STRIA_HASH_NOINLINE __declspec(noinline)
#else
#define STRIA_HASH_NOINLINE
#endif

inline std::uint64_t read_u64_le(const std::uint8_t* ptr) noexcept {
    std::uint64_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

inline std::uint64_t read_u32_le(const std::uint8_t* ptr) noexcept {
    std::uint32_t v = 0;
    std::memcpy(&v, ptr, sizeof(v));
    return static_cast<std::uint64_t>(v);
}

inline std::uint64_t mum_mix(std::uint64_t a, std::uint64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    __extension__ using Uint128 = unsigned __int128;
    const Uint128 prod = static_cast<Uint128>(a) * static_cast<Uint128>(b);
    return static_cast<std::uint64_t>(prod) ^ static_cast<std::uint64_t>(prod >> 64U);
#elif defined(_MSC_VER) && defined(_M_X64)
    std::uint64_t hi = 0;
    const std::uint64_t lo = _umul128(a, b, &hi);
    return lo ^ hi;
#else
    const std::uint64_t a_lo = a & 0xFFFFFFFFULL;
    const std::uint64_t a_hi = a >> 32U;
    const std::uint64_t b_lo = b & 0xFFFFFFFFULL;
    const std::uint64_t b_hi = b >> 32U;
    const std::uint64_t p0 = a_lo * b_lo;
    const std::uint64_t p1 = a_lo * b_hi;
    const std::uint64_t p2 = a_hi * b_lo;
    const std::uint64_t p3 = a_hi * b_hi;
    const std::uint64_t mid = (p0 >> 32U) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    const std::uint64_t lo = (p0 & 0xFFFFFFFFULL) | (mid << 32U);
    const std::uint64_t hi = p3 + (p1 >> 32U) + (p2 >> 32U) + (mid >> 32U);
    return lo ^ hi;
#endif
}

inline constexpr std::uint64_t HASH_SECRET_0 = 0xa0761d6478bd642fULL;
inline constexpr std::uint64_t HASH_SECRET_1 = 0xe7037ed1a0b428dbULL;
inline constexpr std::uint64_t HASH_SECRET_2 = 0x8ebc6af09c88c6e3ULL;
inline constexpr std::uint64_t HASH_SECRET_3 = 0x589965cc75374cc3ULL;

// Cold outlined path for strings > 48 bytes to keep register pressure minimal on hot lookups.
[[nodiscard]] STRIA_HASH_NOINLINE inline std::uint64_t hash_bytes_long(
    const std::uint8_t* p,
    std::size_t len,
    std::uint64_t seed) noexcept {
    std::size_t remaining = len;
    std::uint64_t s1 = seed;
    std::uint64_t s2 = seed;
    do {
        seed = mum_mix(read_u64_le(p) ^ HASH_SECRET_1, read_u64_le(p + 8U) ^ seed);
        s1 = mum_mix(read_u64_le(p + 16U) ^ HASH_SECRET_2, read_u64_le(p + 24U) ^ s1);
        s2 = mum_mix(read_u64_le(p + 32U) ^ HASH_SECRET_3, read_u64_le(p + 40U) ^ s2);
        p += 48U;
        remaining -= 48U;
    } while (remaining > 48U);
    seed ^= s1 ^ s2;
    while (remaining > 16U) {
        seed = mum_mix(read_u64_le(p) ^ HASH_SECRET_1, read_u64_le(p + 8U) ^ seed);
        p += 16U;
        remaining -= 16U;
    }
    const std::uint64_t a = read_u64_le(p + remaining - 16U);
    const std::uint64_t b = read_u64_le(p + remaining - 8U);
    return mum_mix(HASH_SECRET_1 ^ static_cast<std::uint64_t>(len),
                   mum_mix(a ^ HASH_SECRET_1, b ^ seed));
}

#undef STRIA_HASH_NOINLINE

}  // namespace detail

/**
 * Avalanching 64-bit integer mixer using a folded 128-bit multiply.
 *
 * Parameters
 * ----------
 * value : std::uint64_t
 *     Input 64-bit integer or unmixed hash value.
 *
 * Returns
 * -------
 * std::uint64_t
 *     Full-entropy 64-bit hash with avalanche across all output bit slices.
 *
 * Notes
 * -----
 * Defends against low-entropy and stride-aligned keys (e.g. ``k << 16``).
 */
[[nodiscard]] inline std::uint64_t mix64(std::uint64_t value) noexcept {
    return detail::mum_mix(value, 0x9e3779b97f4a7c15ULL);
}

/**
 * High-throughput avalanching 64-bit byte hasher (wyhash-class folded multiply).
 *
 * Parameters
 * ----------
 * data : const void*
 *     Pointer to the byte buffer (may be nullptr only when ``len == 0``).
 * len : std::size_t
 *     Number of bytes to hash.
 *
 * Returns
 * -------
 * std::uint64_t
 *     Full-entropy 64-bit digest.
 *
 * Notes
 * -----
 * Uses ``std::memcpy`` for unaligned reads and never reads outside ``[data, data + len)``.
 * Strings up to 48 bytes take unrolled loop-free paths; longer strings are outlined to keep
 * register pressure low in hot string lookups.
 */
[[nodiscard]] inline std::uint64_t hash_bytes(const void* data, std::size_t len) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t seed = detail::HASH_SECRET_0
                         ^ detail::mum_mix(detail::HASH_SECRET_0, detail::HASH_SECRET_1);
    std::uint64_t a = 0;
    std::uint64_t b = 0;

    if (len <= 16U) {
        if (len >= 4U) {
            const std::size_t mid = (len >> 3U) << 2U;
            a = (detail::read_u32_le(p) << 32U) | detail::read_u32_le(p + mid);
            b = (detail::read_u32_le(p + len - 4U) << 32U)
                | detail::read_u32_le(p + len - 4U - mid);
        } else if (len > 0U) {
            a = (static_cast<std::uint64_t>(p[0]) << 16U)
                | (static_cast<std::uint64_t>(p[len >> 1U]) << 8U)
                | static_cast<std::uint64_t>(p[len - 1U]);
        }
    } else if (len <= 32U) {
        // Branchless unrolled 2-pair path for 17..32 byte strings (typical identifiers/keys).
        seed = detail::mum_mix(detail::read_u64_le(p) ^ detail::HASH_SECRET_1,
                               detail::read_u64_le(p + 8U) ^ seed);
        a = detail::read_u64_le(p + len - 16U);
        b = detail::read_u64_le(p + len - 8U);
    } else if (len <= 48U) {
        seed = detail::mum_mix(detail::read_u64_le(p) ^ detail::HASH_SECRET_1,
                               detail::read_u64_le(p + 8U) ^ seed);
        seed = detail::mum_mix(detail::read_u64_le(p + 16U) ^ detail::HASH_SECRET_1,
                               detail::read_u64_le(p + 24U) ^ seed);
        a = detail::read_u64_le(p + len - 16U);
        b = detail::read_u64_le(p + len - 8U);
    } else {
        return detail::hash_bytes_long(p, len, seed);
    }

    return detail::mum_mix(detail::HASH_SECRET_1 ^ static_cast<std::uint64_t>(len),
                           detail::mum_mix(a ^ detail::HASH_SECRET_1, b ^ seed));
}

/**
 * Concept detecting hash functors that already guarantee 64-bit avalanche dispersion.
 *
 * Notes
 * -----
 * Hashers defining ``using is_avalanching = void;`` bypass ``stria::mix64`` inside the
 * core table engine. All other hashers (including ``std::hash``) are automatically mixed.
 */
template <typename Hasher>
concept IsAvalanching = requires { typename Hasher::is_avalanching; };

/**
 * Default avalanching hasher for ``stria::flat_map``, ``stria::flat_set``, and ``stria::ordered_map``.
 *
 * Notes
 * -----
 * Specializations for integral, enum, pointer, and string types declare
 * ``is_avalanching = void``. String specializations also declare ``is_transparent = void``
 * for zero-allocation lookup with ``std::string_view`` and ``const char*``.
 */
template <typename T, typename Enable = void>
struct Hash {
    [[nodiscard]] std::size_t operator()(const T& value) const
        noexcept(noexcept(std::hash<T>{}(value))) {
        return std::hash<T>{}(value);
    }
};

template <typename T>
struct Hash<T, std::enable_if_t<std::is_integral_v<T> || std::is_enum_v<T>>> {
    using is_avalanching = void;
    using is_transparent = void;

    template <typename U>
        requires(std::is_integral_v<U> || std::is_enum_v<U>)
    [[nodiscard]] std::size_t operator()(U value) const noexcept {
        if constexpr (std::is_enum_v<U>) {
            return static_cast<std::size_t>(
                mix64(static_cast<std::uint64_t>(static_cast<std::underlying_type_t<U>>(value))));
        } else {
            return static_cast<std::size_t>(mix64(static_cast<std::uint64_t>(value)));
        }
    }
};

template <typename T>
struct Hash<T*, void> {
    using is_avalanching = void;

    [[nodiscard]] std::size_t operator()(const T* ptr) const noexcept {
        return static_cast<std::size_t>(mix64(reinterpret_cast<std::uintptr_t>(ptr)));
    }
};

template <>
struct Hash<std::string, void> {
    using is_avalanching = void;
    using is_transparent = void;

    [[nodiscard]] std::size_t operator()(std::string_view sv) const noexcept {
        return static_cast<std::size_t>(hash_bytes(sv.data(), sv.size()));
    }

    [[nodiscard]] std::size_t operator()(const std::string& s) const noexcept {
        return static_cast<std::size_t>(hash_bytes(s.data(), s.size()));
    }

    [[nodiscard]] std::size_t operator()(const char* cstr) const noexcept {
        return static_cast<std::size_t>(hash_bytes(cstr, std::strlen(cstr)));
    }
};

template <>
struct Hash<std::string_view, void> {
    using is_avalanching = void;
    using is_transparent = void;

    [[nodiscard]] std::size_t operator()(std::string_view sv) const noexcept {
        return static_cast<std::size_t>(hash_bytes(sv.data(), sv.size()));
    }

    [[nodiscard]] std::size_t operator()(const std::string& s) const noexcept {
        return static_cast<std::size_t>(hash_bytes(s.data(), s.size()));
    }

    [[nodiscard]] std::size_t operator()(const char* cstr) const noexcept {
        return static_cast<std::size_t>(hash_bytes(cstr, std::strlen(cstr)));
    }
};

}  // namespace stria
