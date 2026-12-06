// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "stria/detail/ordered_table_core.hpp"
#include "stria/detail/probe_engine.hpp"
#include "stria/hash.hpp"

namespace stria {

/**
 * JIT-ready Python 3.7+ insertion-ordered hash map backed by 64B SIMD strata and a dense EntryLog.
 *
 * Parameters
 * ----------
 * Key : typename
 *     Key type stored in the map.
 * Value : typename
 *     Mapped value type. Move-only and non-default-constructible types are supported.
 * Hash : typename
 *     Hash functor (defaults to ``stria::Hash<Key>``).
 * KeyEqual : typename
 *     Equality predicate (defaults to ``std::equal_to<>`` for transparent lookup).
 * Allocator : ByteAllocator
 *     Aligned byte allocator (defaults to ``stria::AlignedHeapAllocator``). Supplying a
 *     bump/lexical arena with ``is_noop_deallocate = true`` enables zero-cost destruction
 *     for trivially destructible ``(Key, Value)``.
 *
 * Notes
 * -----
 * - **Strict insertion order**: New keys append to the dense ``EntryLog``; updating an existing
 *   key overwrites its value in place without changing order or bumping ``version_tag()``.
 * - **Small-dict fast path**: Tables with ``<= 12`` entries allocate zero index groups and probe
 *   an inline 16-byte SIMD ``TagHeader`` in a single vector instruction.
 * - **JIT inline-cache header**: ``version_tag()`` resides at byte offset ``0`` and the dense
 *   ``entries_data()`` pointer resides at byte offset ``8`` of the map object.
 */
template <typename Key,
          typename Value,
          typename Hash = stria::Hash<Key>,
          typename KeyEqual = std::equal_to<>,
          ByteAllocator Allocator = AlignedHeapAllocator>
class ordered_map {
private:
    using Core = detail::OrderedTableCore<Key, Value, Hash, KeyEqual, Allocator>;

public:
    using key_type = Key;
    using mapped_type = Value;
    using value_type = std::pair<const Key, Value>;
    using entry_type = typename Core::Entry;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using hasher = Hash;
    using key_equal = KeyEqual;
    using allocator_type = Allocator;
    using iterator = typename Core::iterator;
    using const_iterator = typename Core::const_iterator;

    static constexpr size_type VERSION_TAG_OFFSET = 0U;
    static constexpr size_type ENTRIES_PTR_OFFSET = 8U;

    ordered_map() noexcept(std::is_nothrow_default_constructible_v<Core>) = default;

    explicit ordered_map(size_type expected_elements,
                         const Hash& hash = Hash{},
                         const KeyEqual& eq = KeyEqual{},
                         const Allocator& alloc = Allocator{})
        : core_(expected_elements, hash, eq, alloc) {}

    template <typename InputIt>
    ordered_map(InputIt first,
                InputIt last,
                size_type expected_elements = 0U,
                const Hash& hash = Hash{},
                const KeyEqual& eq = KeyEqual{},
                const Allocator& alloc = Allocator{})
        : core_(expected_elements, hash, eq, alloc) {
        for (; first != last; ++first) {
            emplace(first->first, first->second);
        }
    }

    ordered_map(std::initializer_list<value_type> init,
                size_type expected_elements = 0U,
                const Hash& hash = Hash{},
                const KeyEqual& eq = KeyEqual{},
                const Allocator& alloc = Allocator{})
        : core_(expected_elements > init.size() ? expected_elements : init.size(),
                hash,
                eq,
                alloc) {
        for (const auto& entry : init) {
            emplace(entry.first, entry.second);
        }
    }

    [[nodiscard]] bool empty() const noexcept { return core_.empty(); }
    [[nodiscard]] size_type size() const noexcept { return core_.size(); }
    [[nodiscard]] size_type capacity() const noexcept { return core_.capacity(); }
    [[nodiscard]] size_type memory_usage_bytes() const noexcept {
        return core_.memory_usage_bytes();
    }
    [[nodiscard]] const Hash& hash_function() const noexcept { return core_.hash_function(); }
    [[nodiscard]] const KeyEqual& key_eq() const noexcept { return core_.key_eq(); }
    [[nodiscard]] const Allocator& get_allocator() const noexcept { return core_.get_allocator(); }

    /**
     * Monotonic structural version tag for JIT inline-cache guards (byte offset 0).
     *
     * Notes
     * -----
     * Incremented on insertion, erasure, clear, compaction, and growth. Overwriting an
     * existing key's mapped value does NOT increment ``version_tag()``.
     */
    [[nodiscard]] std::uint64_t version_tag() const noexcept { return core_.version_tag(); }

    /**
     * Compute the mixed 64-bit hash used internally for ``find_index_prehashed`` and
     * ``insert_or_assign_index``.
     */
    [[nodiscard]] std::uint64_t hash_key(const Key& key) const
        noexcept(std::is_nothrow_invocable_v<const Hash&, const Key&>) {
        return core_.hash_key(key);
    }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] std::uint64_t hash_key(const Query& key) const
        noexcept(std::is_nothrow_invocable_v<const Hash&, const Query&>) {
        return core_.hash_key(key);
    }

    /**
     * Look up a key's dense entry index for JIT inline-cache population.
     *
     * Returns
     * -------
     * std::int32_t
     *     Non-negative entry index into ``entries_data()`` on hit, or ``-1`` on miss.
     */
    [[nodiscard]] std::int32_t find_index(const Key& key) const { return core_.find_index(key); }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] std::int32_t find_index(const Query& key) const {
        return core_.find_index(key);
    }

    /**
     * Look up a key's dense entry index using a caller-precomputed hash from ``hash_key()``.
     */
    [[nodiscard]] std::int32_t find_index_prehashed(const Key& key, std::uint64_t hash) const {
        return core_.find_index_prehashed(key, hash);
    }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] std::int32_t find_index_prehashed(const Query& key, std::uint64_t hash) const {
        return core_.find_index_prehashed(key, hash);
    }

    /**
     * Insert or overwrite a key using a caller-precomputed hash from ``hash_key()``.
     *
     * Returns
     * -------
     * std::pair<std::int32_t, bool>
     *     ``{entry_index, true}`` if inserted (bumping ``version_tag()``), or
     *     ``{entry_index, false}`` if updated in place (preserving ``version_tag()``).
     */
    template <typename KeyArg, typename ValArg>
    std::pair<std::int32_t, bool> insert_or_assign_index(KeyArg&& key,
                                                         std::uint64_t hash,
                                                         ValArg&& value) {
        return core_.insert_or_assign_index(std::forward<KeyArg>(key), hash,
                                            std::forward<ValArg>(value));
    }

    /**
     * Direct O(1) unchecked indexed value access for validated JIT inline-cache hits.
     */
    [[nodiscard]] Value& value_at_index(std::int32_t idx) noexcept {
        return core_.value_at_index(idx);
    }

    [[nodiscard]] const Value& value_at_index(std::int32_t idx) const noexcept {
        return core_.value_at_index(idx);
    }

    [[nodiscard]] const Key& key_at_index(std::int32_t idx) const noexcept {
        return core_.key_at_index(idx);
    }

    /**
     * Base pointer to the contiguous dense ``EntryLog`` array (byte offset 8).
     */
    [[nodiscard]] entry_type* entries_data() noexcept { return core_.entries_data(); }
    [[nodiscard]] const entry_type* entries_data() const noexcept { return core_.entries_data(); }

    [[nodiscard]] iterator begin() noexcept { return core_.begin(); }
    [[nodiscard]] const_iterator begin() const noexcept { return core_.begin(); }
    [[nodiscard]] const_iterator cbegin() const noexcept { return core_.cbegin(); }
    [[nodiscard]] iterator end() noexcept { return core_.end(); }
    [[nodiscard]] const_iterator end() const noexcept { return core_.end(); }
    [[nodiscard]] const_iterator cend() const noexcept { return core_.cend(); }

    /**
     * Visit every live ``(const Key&, Value&)`` entry in exact insertion order.
     */
    template <typename Fn>
    void for_each(Fn&& fn) {
        core_.for_each(std::forward<Fn>(fn));
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        core_.for_each(std::forward<Fn>(fn));
    }

    void clear() noexcept { core_.clear(); }
    void reserve(size_type count) { core_.reserve(count); }
    void shrink_to_fit() { core_.shrink_to_fit(); }
    void swap(ordered_map& other) noexcept { core_.swap(other.core_); }

    friend void swap(ordered_map& lhs, ordered_map& rhs) noexcept { lhs.swap(rhs); }

    [[nodiscard]] iterator find(const Key& key) { return core_.find(key); }
    [[nodiscard]] const_iterator find(const Key& key) const { return core_.find(key); }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] iterator find(const Query& key) {
        return core_.find(key);
    }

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

    /**
     * Look up a mapped value by key, throwing ``std::out_of_range`` if absent.
     */
    [[nodiscard]] Value& at(const Key& key) {
        const std::int32_t idx = find_index(key);
        if (idx < 0) {
            throw std::out_of_range("stria::ordered_map::at: key not found");
        }
        return value_at_index(idx);
    }

    [[nodiscard]] const Value& at(const Key& key) const {
        const std::int32_t idx = find_index(key);
        if (idx < 0) {
            throw std::out_of_range("stria::ordered_map::at: key not found");
        }
        return value_at_index(idx);
    }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] Value& at(const Query& key) {
        const std::int32_t idx = find_index(key);
        if (idx < 0) {
            throw std::out_of_range("stria::ordered_map::at: key not found");
        }
        return value_at_index(idx);
    }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] const Value& at(const Query& key) const {
        const std::int32_t idx = find_index(key);
        if (idx < 0) {
            throw std::out_of_range("stria::ordered_map::at: key not found");
        }
        return value_at_index(idx);
    }

    Value& operator[](const Key& key) { return try_emplace(key).first->second; }
    Value& operator[](Key&& key) { return try_emplace(std::move(key)).first->second; }

    std::pair<iterator, bool> insert(const value_type& entry) {
        return core_.try_emplace_impl(entry.first, entry.second);
    }

    std::pair<iterator, bool> insert(value_type&& entry) {
        return core_.try_emplace_impl(std::move(entry.first), std::move(entry.second));
    }

    template <typename Pair>
        requires std::constructible_from<value_type, Pair&&>
    std::pair<iterator, bool> insert(Pair&& entry) {
        return core_.try_emplace_impl(std::forward<Pair>(entry).first,
                                      std::forward<Pair>(entry).second);
    }

    template <typename KeyArg, typename... ValArgs>
    std::pair<iterator, bool> emplace(KeyArg&& key, ValArgs&&... args) {
        return core_.try_emplace_impl(std::forward<KeyArg>(key), std::forward<ValArgs>(args)...);
    }

    template <typename... ValArgs>
    std::pair<iterator, bool> try_emplace(const Key& key, ValArgs&&... args) {
        return core_.try_emplace_impl(key, std::forward<ValArgs>(args)...);
    }

    template <typename... ValArgs>
    std::pair<iterator, bool> try_emplace(Key&& key, ValArgs&&... args) {
        return core_.try_emplace_impl(std::move(key), std::forward<ValArgs>(args)...);
    }

    template <typename Query, typename... ValArgs>
        requires(detail::TransparentPair<Hash, KeyEqual> && std::constructible_from<Key, Query&&>)
    std::pair<iterator, bool> try_emplace(Query&& key, ValArgs&&... args) {
        return core_.try_emplace_impl(std::forward<Query>(key), std::forward<ValArgs>(args)...);
    }

    template <typename ValArg>
    std::pair<iterator, bool> insert_or_assign(const Key& key, ValArg&& value) {
        auto [it, inserted] = core_.try_emplace_impl(key, std::forward<ValArg>(value));
        if (!inserted) {
            it->second = std::forward<ValArg>(value);
        }
        return {it, inserted};
    }

    template <typename ValArg>
    std::pair<iterator, bool> insert_or_assign(Key&& key, ValArg&& value) {
        auto [it, inserted] = core_.try_emplace_impl(std::move(key), std::forward<ValArg>(value));
        if (!inserted) {
            it->second = std::forward<ValArg>(value);
        }
        return {it, inserted};
    }

    size_type erase(const Key& key) { return core_.erase_key(key); }

    template <typename Query>
        requires(detail::TransparentPair<Hash, KeyEqual>
                 && !std::convertible_to<Query, iterator>
                 && !std::convertible_to<Query, const_iterator>)
    size_type erase(const Query& key) {
        return core_.erase_key(key);
    }

    iterator erase(iterator pos) noexcept(std::is_nothrow_invocable_v<const Hash&, const Key&>) {
        return core_.erase_pos(const_iterator(pos));
    }

    iterator erase(const_iterator pos) noexcept(
        std::is_nothrow_invocable_v<const Hash&, const Key&>) {
        return core_.erase_pos(pos);
    }

    [[nodiscard]] bool operator==(const ordered_map& other) const {
        if (size() != other.size()) {
            return false;
        }
        for (const auto [k, v] : *this) {
            const std::int32_t idx = other.find_index(k);
            if (idx < 0 || !(other.value_at_index(idx) == v)) {
                return false;
            }
        }
        return true;
    }

private:
    Core core_{};
};

}  // namespace stria
