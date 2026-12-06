// SPDX-License-Identifier: BSD-2-Clause
#pragma once

/**
 * Umbrella header exposing ``vectab::flat_map``, ``vectab::flat_set``, and ``vectab::Hash``.
 *
 * Notes
 * -----
 * Public headers remain strictly C++20 stdlib-only; Google Highway SIMD kernels are
 * compiled privately in ``libvectab``.
 */

#include "vectab/flat_map.hpp"
#include "vectab/flat_set.hpp"
#include "vectab/hash.hpp"
