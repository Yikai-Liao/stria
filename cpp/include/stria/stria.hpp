// SPDX-License-Identifier: BSD-2-Clause
#pragma once

/**
 * Umbrella header exposing ``stria::flat_map``, ``stria::flat_set``, ``stria::ordered_map``,
 * ``stria::Hash``, and ``stria::ByteAllocator``.
 *
 * Notes
 * -----
 * Public headers remain strictly C++20 stdlib-only; Google Highway SIMD kernels are
 * compiled privately in ``libstria``.
 */

#include "stria/flat_map.hpp"
#include "stria/flat_set.hpp"
#include "stria/hash.hpp"
#include "stria/ordered_map.hpp"
