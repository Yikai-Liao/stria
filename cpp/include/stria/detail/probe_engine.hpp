// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#include "stria/hash.hpp"

#if defined(_MSC_VER)
#include <xmmintrin.h>
#endif

namespace stria {

/**
 * Concept for low-level aligned byte allocators (heap or bump arena).
 *
 * Notes
 * -----
 * Allocators with ``is_noop_deallocate == true`` (such as lexical/bump arenas like
 * ``dct8::lexical_arena``) enable zero-cost O(1) destruction for trivially destructible
 * keys and values.
 */
template <typename Alloc>
concept ByteAllocator = requires(Alloc& alloc, void* ptr, std::size_t bytes, std::size_t align) {
    { alloc.allocate_bytes(bytes, align) } -> std::same_as<void*>;
    { alloc.deallocate_bytes(ptr, bytes, align) } noexcept -> std::same_as<void>;
    { Alloc::is_noop_deallocate } -> std::convertible_to<bool>;
};

/**
 * Default over-aligned heap byte allocator backed by C++20 aligned ``operator new/delete``.
 */
struct AlignedHeapAllocator {
    static constexpr bool is_noop_deallocate = false;

    [[nodiscard]] void* allocate_bytes(std::size_t bytes, std::size_t align) const {
        return ::operator new(bytes, std::align_val_t{align});
    }

    void deallocate_bytes(void* ptr, std::size_t /*bytes*/, std::size_t align) const noexcept {
        if (ptr != nullptr) {
            ::operator delete(ptr, std::align_val_t{align});
        }
    }
};

static_assert(ByteAllocator<AlignedHeapAllocator>);

namespace detail {

#if defined(__clang__) || defined(__GNUC__)
#define STRIA_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define STRIA_NOINLINE __declspec(noinline)
#else
#define STRIA_NOINLINE
#endif

// L1D read prefetch (ARM64: prfm pldl1keep; x86_64: prefetcht0).
inline void prefetch_read(const void* ptr) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    __builtin_prefetch(ptr, 0, 3);
#elif defined(_MSC_VER)
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#else
    (void)ptr;
#endif
}

template <typename Hash, typename KeyEqual>
concept TransparentPair =
    requires {
        typename Hash::is_transparent;
        typename KeyEqual::is_transparent;
    };

template <typename Hash, typename Query>
[[nodiscard]] inline std::uint64_t mix_hash(const Hash& hasher, const Query& key) noexcept(
    std::is_nothrow_invocable_v<const Hash&, const Query&>) {
    const auto raw = static_cast<std::uint64_t>(hasher(key));
    if constexpr (IsAvalanching<Hash>) {
        return raw;
    } else {
        return mix64(raw);
    }
}

[[nodiscard]] constexpr std::size_t next_pow2_min2(std::size_t n) noexcept {
    return n <= 2U ? 2U : std::bit_ceil(n);
}

[[nodiscard]] constexpr std::uint32_t shift_for(std::size_t num_groups) noexcept {
    return static_cast<std::uint32_t>(64U - static_cast<unsigned>(std::countr_zero(num_groups)));
}

template <typename Group>
[[nodiscard]] constexpr std::size_t max_size_for(std::size_t num_groups) noexcept {
    const std::size_t total_slots = num_groups * Group::SLOTS;
    const std::size_t scaled = (total_slots * Group::LOAD_NUM) / Group::LOAD_DEN;
    return scaled >= total_slots ? total_slots - 1U : (scaled == 0U ? 1U : scaled);
}

template <typename Group>
[[nodiscard]] constexpr std::size_t groups_needed_for(std::size_t element_count) noexcept {
    if (element_count == 0U) {
        return 2U;
    }
    const std::size_t min_slots =
        ((element_count * Group::LOAD_DEN) + Group::LOAD_NUM - 1U) / Group::LOAD_NUM;
    std::size_t groups = next_pow2_min2((min_slots + Group::SLOTS - 1U) / Group::SLOTS);
    while (max_size_for<Group>(groups) < element_count) {
        groups *= 2U;
    }
    return groups;
}

// Single authority for independent double-hashed triangular probing over 2^p groups.
// Odd stride guarantees a duplicate-free permutation over all 2^p groups.
struct ProbeSeq {
    std::size_t idx;
    std::size_t step;
    std::size_t delta;
    std::size_t mask;
    std::size_t depth = 0U;

    ProbeSeq(std::uint64_t hash, std::uint32_t shift, std::size_t group_mask) noexcept
        : idx(static_cast<std::size_t>(hash >> shift)),
          step(static_cast<std::size_t>((hash >> 12U) | 1U)),
          delta(step),
          mask(group_mask) {}

    [[nodiscard]] std::size_t group_index() const noexcept { return idx; }

    void advance() noexcept {
        idx = (idx + delta) & mask;
        delta += step;
        ++depth;
    }
};

// Shared group-probing primitives over DirectSimdGroup, TagSimdGroup, and IndexedTagGroup.
template <typename Group>
struct GroupProber {
    struct Placement {
        std::size_t group_idx;
        std::uint32_t slot;
        std::size_t depth;
    };

    template <bool Increment>
    static void update_predecessors(Group* base,
                                    std::size_t mask,
                                    std::uint32_t shift,
                                    std::uint64_t hash,
                                    std::size_t depth) noexcept {
        ProbeSeq seq(hash, shift, mask);
        for (std::size_t d = 0; d < depth; ++d) {
            if constexpr (Increment) {
                base[seq.group_index()].inc_overflow(hash);
            } else {
                base[seq.group_index()].dec_overflow(hash);
            }
            seq.advance();
        }
    }

    static void heal_predecessors_to(Group* base,
                                     std::size_t mask,
                                     std::uint32_t shift,
                                     std::uint64_t hash,
                                     std::size_t resident_group) noexcept {
        ProbeSeq seq(hash, shift, mask);
        while (seq.group_index() != resident_group) {
            base[seq.group_index()].dec_overflow(hash);
            seq.advance();
        }
    }

    [[nodiscard]] static Placement find_empty_slot(Group* base,
                                                   std::size_t mask,
                                                   std::uint32_t shift,
                                                   std::uint64_t hash) noexcept {
        ProbeSeq seq(hash, shift, mask);
        for (;;) {
            const auto empty_mask = base[seq.group_index()].match_empty();
            if (empty_mask.any()) [[likely]] {
                return Placement{seq.group_index(), empty_mask.first(), seq.depth};
            }
            seq.advance();
        }
    }

    static void erase_slot_and_heal(Group* base,
                                    std::size_t mask,
                                    std::uint32_t shift,
                                    std::uint64_t hash,
                                    std::size_t group_idx,
                                    std::uint32_t slot,
                                    std::size_t depth) noexcept {
        base[group_idx].erase_at(slot);
        if (depth > 0U) {
            update_predecessors<false>(base, mask, shift, hash, depth);
        }
    }
};

// Exception-safe RAII guard for group array allocation via ByteAllocator.
// Constructs only group metadata (zero double-zeroing of uninitialized payload arrays).
template <typename Group, ByteAllocator Allocator>
class GroupAllocation {
public:
    Group* ptr = nullptr;
    std::size_t count = 0U;

    GroupAllocation(Allocator& alloc, std::size_t num_groups) : count(num_groups), alloc_(&alloc) {
        const std::size_t bytes = num_groups * sizeof(Group);
        void* const raw = alloc.allocate_bytes(bytes, alignof(Group));
        ptr = static_cast<Group*>(raw);
        for (std::size_t i = 0; i < num_groups; ++i) {
            std::construct_at(ptr + i);
        }
    }

    GroupAllocation(const GroupAllocation&) = delete;
    GroupAllocation& operator=(const GroupAllocation&) = delete;

    ~GroupAllocation() noexcept {
        if (ptr != nullptr) {
            for (std::size_t i = 0; i < count; ++i) {
                ptr[i].destroy_all();
            }
            if constexpr (!Allocator::is_noop_deallocate) {
                alloc_->deallocate_bytes(ptr, count * sizeof(Group), alignof(Group));
            }
        }
    }

    [[nodiscard]] Group* release() noexcept {
        count = 0U;
        return std::exchange(ptr, nullptr);
    }

private:
    Allocator* alloc_;
};

}  // namespace detail
}  // namespace stria
