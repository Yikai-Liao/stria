// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <span>
#include <type_traits>
#include <utility>

#include "stria/detail/probe_engine.hpp"
#include "stria/detail/table_core.hpp"
#include "stria/hash.hpp"

namespace stria {

/**
 * High-throughput open-addressing flat hash set sharing ``TableCore`` with ``flat_map``.
 *
 * Parameters
 * ----------
 * Key : typename
 *     Key type stored in the set. Fixed-width 32/64-bit integers and pointers with
 *     standard equality automatically use a single 64-byte cache-line ``DirectSimdGroup``
 *     with zero value storage overhead.
 * Hash : typename
 *     Hash functor (defaults to ``stria::Hash<Key>``).
 * KeyEqual : typename
 *     Equality predicate (defaults to ``std::equal_to<>``).
 * Allocator : ByteAllocator
 *     Aligned byte allocator (defaults to ``stria::AlignedHeapAllocator``).
 *
 * Notes
 * -----
 * Derived directly from ``TableCore<Key, EmptyValue, Hash, KeyEqual, Allocator>`` so all
 * probing, self-healing ``OverflowFilter`` maintenance, and SIMD matching share one authority.
 */
template <typename Key,
          typename Hash = stria::Hash<Key>,
          typename KeyEqual = std::equal_to<>,
          ByteAllocator Allocator = AlignedHeapAllocator>
class flat_set {
private:
    using Core = detail::TableCore<Key, detail::EmptyValue, Hash, KeyEqual, Allocator>;

public:
    using key_type = Key;
    using value_type = Key;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using hasher = Hash;
    using key_equal = KeyEqual;
    using allocator_type = Allocator;
    using iterator = typename Core::const_iterator;
    using const_iterator = typename Core::const_iterator;

    flat_set() noexcept(std::is_nothrow_default_constructible_v<Core>) = default;

    explicit flat_set(size_type expected_elements,
                      const Hash& hash = Hash{},
                      const KeyEqual& eq = KeyEqual{},
                      const Allocator& alloc = Allocator{})
        : core_(expected_elements, hash, eq, alloc) {}

    template <typename InputIt>
    flat_set(InputIt first,
             InputIt last,
             size_type expected_elements = 0U,
             const Hash& hash = Hash{},
             const KeyEqual& eq = KeyEqual{},
             const Allocator& alloc = Allocator{})
        : core_(expected_elements, hash, eq, alloc) {
        for (; first != last; ++first) {
            emplace(*first);
        }
    }

    flat_set(std::initializer_list<Key> init,
             size_type expected_elements = 0U,
             const Hash& hash = Hash{},
             const KeyEqual& eq = KeyEqual{},
             const Allocator& alloc = Allocator{})
        : core_(expected_elements > init.size() ? expected_elements : init.size(),
                hash,
                eq,
                alloc) {
        for (const auto& key : init) {
            emplace(key);
        }
    }

    [[nodiscard]] bool empty() const noexcept { return core_.empty(); }
    [[nodiscard]] size_type size() const noexcept { return core_.size(); }
    [[nodiscard]] size_type capacity() const noexcept { return core_.capacity(); }
    [[nodiscard]] size_type bucket_count() const noexcept { return core_.bucket_count(); }
    [[nodiscard]] size_type memory_usage_bytes() const noexcept {
        return core_.memory_usage_bytes();
    }
    [[nodiscard]] float load_factor() const noexcept { return core_.load_factor(); }
    [[nodiscard]] float max_load_factor() const noexcept { return core_.max_load_factor(); }
    [[nodiscard]] const Hash& hash_function() const noexcept { return core_.hash_function(); }
    [[nodiscard]] const KeyEqual& key_eq() const noexcept { return core_.key_eq(); }
    [[nodiscard]] const Allocator& get_allocator() const noexcept { return core_.get_allocator(); }

    [[nodiscard]] const_iterator begin() const noexcept { return core_.begin(); }
    [[nodiscard]] const_iterator cbegin() const noexcept { return core_.cbegin(); }
    [[nodiscard]] const_iterator end() const noexcept { return core_.end(); }
    [[nodiscard]] const_iterator cend() const noexcept { return core_.cend(); }

    /**
     * Visit every live ``const Key&`` entry with zero iterator wrapper overhead.
     */
    template <typename Fn>
    void for_each(Fn&& fn) const {
        core_.for_each(std::forward<Fn>(fn));
    }

    void clear() noexcept { core_.clear(); }
    void reserve(size_type count) { core_.reserve(count); }
    void rehash(size_type min_slots) { core_.rehash(min_slots); }
    void shrink_to_fit() { core_.shrink_to_fit(); }
    void swap(flat_set& other) noexcept { core_.swap(other.core_); }

    friend void swap(flat_set& lhs, flat_set& rhs) noexcept { lhs.swap(rhs); }

    [[nodiscard]] const_iterator find(const Key& key) const { return core_.find(key); }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] const_iterator find(const Query& key) const {
        return core_.find(key);
    }

    [[nodiscard]] bool contains(const Key& key) const { return core_.contains(key); }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] bool contains(const Query& key) const {
        return core_.contains(key);
    }

    [[nodiscard]] size_type count(const Key& key) const { return core_.count(key); }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] size_type count(const Query& key) const {
        return core_.count(key);
    }

    void contains_batch(std::span<const Key> keys, std::span<std::uint8_t> out) const {
        core_.contains_batch(keys, out);
    }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    void contains_batch(std::span<const Query> keys, std::span<std::uint8_t> out) const {
        core_.contains_batch(keys, out);
    }

    template <typename KeysRange>
        requires(detail::TransparentPair<Hash, KeyEqual>
                 && requires(const KeysRange& r) { std::span{r}; })
    void contains_batch(const KeysRange& keys, std::span<std::uint8_t> out) const {
        auto s = std::span{keys};
        core_.contains_batch(std::span<const typename decltype(s)::value_type>{s.data(), s.size()},
                             out);
    }

    std::pair<const_iterator, bool> insert(const Key& key) {
        auto [it, inserted] = core_.try_emplace_impl(key);
        return {const_iterator(it), inserted};
    }

    std::pair<const_iterator, bool> insert(Key&& key) {
        auto [it, inserted] = core_.try_emplace_impl(std::move(key));
        return {const_iterator(it), inserted};
    }

    template <typename KeyArg>
        requires std::constructible_from<Key, KeyArg&&>
    std::pair<const_iterator, bool> emplace(KeyArg&& key) {
        auto [it, inserted] = core_.try_emplace_impl(std::forward<KeyArg>(key));
        return {const_iterator(it), inserted};
    }

    size_type erase(const Key& key) { return core_.erase_key(key); }

    template <typename Query>
        requires(detail::TransparentPair<Hash, KeyEqual>
                 && !std::convertible_to<Query, const_iterator>)
    size_type erase(const Query& key) {
        return core_.erase_key(key);
    }

    const_iterator erase(const_iterator pos) noexcept(
        std::is_nothrow_invocable_v<const Hash&, const Key&>) {
        return const_iterator(core_.erase_pos(pos));
    }

    [[nodiscard]] bool operator==(const flat_set& other) const {
        if (size() != other.size()) {
            return false;
        }
        for (const auto& key : *this) {
            if (!other.contains(key)) {
                return false;
            }
        }
        return true;
    }

private:
    Core core_{};
};

}  // namespace stria
