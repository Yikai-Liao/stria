// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "stria/detail/probe_engine.hpp"
#include "stria/detail/table_core.hpp"
#include "stria/hash.hpp"

namespace stria {

/**
 * High-throughput open-addressing flat hash map backed by cache-line SIMD groups.
 *
 * Parameters
 * ----------
 * Key : typename
 *     Key type stored in the table. Fixed-width 32/64-bit integers and pointers with
 *     standard equality automatically use ``DirectSimdGroup``; all other keys use
 *     co-located ``TagSimdGroup``.
 * Value : typename
 *     Mapped value type. Move-only and non-default-constructible types are supported.
 * Hash : typename
 *     Hash functor (defaults to ``stria::Hash<Key>``). Non-avalanching hashers are
 *     automatically mixed via ``stria::mix64``.
 * KeyEqual : typename
 *     Equality predicate (defaults to ``std::equal_to<>`` for transparent lookup).
 * Allocator : ByteAllocator
 *     Aligned byte allocator (defaults to ``stria::AlignedHeapAllocator``).
 *
 * Notes
 * -----
 * Uses a shared 8 x 4-bit self-healing ``OverflowFilter`` with zero tombstones and
 * zero sticky-overflow rot. Iterator dereference yields a lightweight reference proxy
 * ``{ const Key& first; Value& second; }`` supporting structured bindings and ``it->second``.
 */
template <typename Key,
          typename Value,
          typename Hash = stria::Hash<Key>,
          typename KeyEqual = std::equal_to<>,
          ByteAllocator Allocator = AlignedHeapAllocator>
class flat_map {
private:
    using Core = detail::TableCore<Key, Value, Hash, KeyEqual, Allocator>;

public:
    using key_type = Key;
    using mapped_type = Value;
    using value_type = std::pair<const Key, Value>;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using hasher = Hash;
    using key_equal = KeyEqual;
    using allocator_type = Allocator;
    using iterator = typename Core::iterator;
    using const_iterator = typename Core::const_iterator;

    flat_map() noexcept(std::is_nothrow_default_constructible_v<Core>) = default;

    explicit flat_map(size_type expected_elements,
                      const Hash& hash = Hash{},
                      const KeyEqual& eq = KeyEqual{},
                      const Allocator& alloc = Allocator{})
        : core_(expected_elements, hash, eq, alloc) {}

    template <typename InputIt>
    flat_map(InputIt first,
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

    flat_map(std::initializer_list<value_type> init,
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
    [[nodiscard]] size_type bucket_count() const noexcept { return core_.bucket_count(); }
    [[nodiscard]] size_type memory_usage_bytes() const noexcept {
        return core_.memory_usage_bytes();
    }
    [[nodiscard]] float load_factor() const noexcept { return core_.load_factor(); }
    [[nodiscard]] float max_load_factor() const noexcept { return core_.max_load_factor(); }
    [[nodiscard]] const Hash& hash_function() const noexcept { return core_.hash_function(); }
    [[nodiscard]] const KeyEqual& key_eq() const noexcept { return core_.key_eq(); }
    [[nodiscard]] const Allocator& get_allocator() const noexcept { return core_.get_allocator(); }

    [[nodiscard]] iterator begin() noexcept { return core_.begin(); }
    [[nodiscard]] const_iterator begin() const noexcept { return core_.begin(); }
    [[nodiscard]] const_iterator cbegin() const noexcept { return core_.cbegin(); }
    [[nodiscard]] iterator end() noexcept { return core_.end(); }
    [[nodiscard]] const_iterator end() const noexcept { return core_.end(); }
    [[nodiscard]] const_iterator cend() const noexcept { return core_.cend(); }

    /**
     * Visit every live ``(const Key&, Value&)`` entry with zero iterator wrapper overhead.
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
    void rehash(size_type min_slots) { core_.rehash(min_slots); }
    void shrink_to_fit() { core_.shrink_to_fit(); }
    void swap(flat_map& other) noexcept { core_.swap(other.core_); }

    friend void swap(flat_map& lhs, flat_map& rhs) noexcept { lhs.swap(rhs); }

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
     * Look up a mapped value by key, throwing if absent.
     *
     * Parameters
     * ----------
     * key : const Key&
     *     Key to locate.
     *
     * Returns
     * -------
     * Value&
     *     Reference to the mapped value.
     *
     * Throws
     * ------
     * std::out_of_range
     *     If ``key`` is not present in the map.
     */
    [[nodiscard]] Value& at(const Key& key) {
        auto it = find(key);
        if (it == end()) {
            throw std::out_of_range("stria::flat_map::at: key not found");
        }
        return it->second;
    }

    [[nodiscard]] const Value& at(const Key& key) const {
        auto it = find(key);
        if (it == end()) {
            throw std::out_of_range("stria::flat_map::at: key not found");
        }
        return it->second;
    }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] Value& at(const Query& key) {
        auto it = find(key);
        if (it == end()) {
            throw std::out_of_range("stria::flat_map::at: key not found");
        }
        return it->second;
    }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    [[nodiscard]] const Value& at(const Query& key) const {
        auto it = find(key);
        if (it == end()) {
            throw std::out_of_range("stria::flat_map::at: key not found");
        }
        return it->second;
    }

    Value& operator[](const Key& key) { return try_emplace(key).first->second; }
    Value& operator[](Key&& key) { return try_emplace(std::move(key)).first->second; }

    /**
     * Single-pass software-pipelined batch lookup consuming hits while each group is hot in L1D.
     *
     * Parameters
     * ----------
     * keys : std::span<const Query>
     *     Input keys to query.
     * on_hit : Fn(std::size_t index, const Key& key, Value& value)
     *     Callback invoked immediately on hit while the resident cache line is in L1D.
     * on_miss : Fn(std::size_t index)
     *     Callback invoked on miss.
     */
    template <typename OnHit, typename OnMiss>
    void find_batch_each(std::span<const Key> keys, OnHit&& on_hit, OnMiss&& on_miss) {
        core_.find_batch_each(keys, std::forward<OnHit>(on_hit), std::forward<OnMiss>(on_miss));
    }

    template <typename OnHit, typename OnMiss>
    void find_batch_each(std::span<const Key> keys, OnHit&& on_hit, OnMiss&& on_miss) const {
        core_.find_batch_each(keys, std::forward<OnHit>(on_hit), std::forward<OnMiss>(on_miss));
    }

    template <typename Query, typename OnHit, typename OnMiss>
        requires detail::TransparentPair<Hash, KeyEqual>
    void find_batch_each(std::span<const Query> keys, OnHit&& on_hit, OnMiss&& on_miss) {
        core_.find_batch_each(keys, std::forward<OnHit>(on_hit), std::forward<OnMiss>(on_miss));
    }

    template <typename Query, typename OnHit, typename OnMiss>
        requires detail::TransparentPair<Hash, KeyEqual>
    void find_batch_each(std::span<const Query> keys, OnHit&& on_hit, OnMiss&& on_miss) const {
        core_.find_batch_each(keys, std::forward<OnHit>(on_hit), std::forward<OnMiss>(on_miss));
    }

    template <typename KeysRange, typename OnHit, typename OnMiss>
        requires(detail::TransparentPair<Hash, KeyEqual>
                 && requires(const KeysRange& r) { std::span{r}; })
    void find_batch_each(const KeysRange& keys, OnHit&& on_hit, OnMiss&& on_miss) {
        auto s = std::span{keys};
        core_.find_batch_each(std::span<const typename decltype(s)::value_type>{s.data(), s.size()},
                              std::forward<OnHit>(on_hit), std::forward<OnMiss>(on_miss));
    }

    template <typename KeysRange, typename OnHit, typename OnMiss>
        requires(detail::TransparentPair<Hash, KeyEqual>
                 && requires(const KeysRange& r) { std::span{r}; })
    void find_batch_each(const KeysRange& keys, OnHit&& on_hit, OnMiss&& on_miss) const {
        auto s = std::span{keys};
        core_.find_batch_each(std::span<const typename decltype(s)::value_type>{s.data(), s.size()},
                              std::forward<OnHit>(on_hit), std::forward<OnMiss>(on_miss));
    }

    /**
     * Software-pipelined batch lookup resolving mapped pointers for L3/DRAM-resident maps.
     *
     * Parameters
     * ----------
     * keys : std::span<const Query>
     *     Input keys to query.
     * out : std::span<Value*>
     *     Output pointer buffer of identical length; receives ``&value`` on hit or ``nullptr``.
     *
     * Throws
     * ------
     * std::invalid_argument
     *     If ``keys.size() != out.size()``.
     */
    void find_batch(std::span<const Key> keys, std::span<Value*> out) {
        core_.find_batch(keys, out);
    }

    void find_batch(std::span<const Key> keys, std::span<const Value*> out) const {
        core_.find_batch(keys, out);
    }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    void find_batch(std::span<const Query> keys, std::span<Value*> out) {
        core_.find_batch(keys, out);
    }

    template <typename Query>
        requires detail::TransparentPair<Hash, KeyEqual>
    void find_batch(std::span<const Query> keys, std::span<const Value*> out) const {
        core_.find_batch(keys, out);
    }

    template <typename KeysRange>
        requires(detail::TransparentPair<Hash, KeyEqual>
                 && requires(const KeysRange& r) { std::span{r}; })
    void find_batch(const KeysRange& keys, std::span<Value*> out) {
        auto s = std::span{keys};
        core_.find_batch(std::span<const typename decltype(s)::value_type>{s.data(), s.size()}, out);
    }

    template <typename KeysRange>
        requires(detail::TransparentPair<Hash, KeyEqual>
                 && requires(const KeysRange& r) { std::span{r}; })
    void find_batch(const KeysRange& keys, std::span<const Value*> out) const {
        auto s = std::span{keys};
        core_.find_batch(std::span<const typename decltype(s)::value_type>{s.data(), s.size()}, out);
    }

    /**
     * Software-pipelined batch membership query writing 1 (hit) or 0 (miss).
     *
     * Parameters
     * ----------
     * keys : std::span<const Query>
     *     Input keys to test.
     * out : std::span<std::uint8_t>
     *     Output byte buffer of identical length.
     *
     * Throws
     * ------
     * std::invalid_argument
     *     If ``keys.size() != out.size()``.
     */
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

    [[nodiscard]] bool operator==(const flat_map& other) const {
        if (size() != other.size()) {
            return false;
        }
        for (const auto [k, v] : *this) {
            auto it = other.find(k);
            if (it == other.end() || !(it->second == v)) {
                return false;
            }
        }
        return true;
    }

private:
    Core core_{};
};

}  // namespace stria
