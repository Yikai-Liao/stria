# Rust Implementation Rules (`rust/`)

Follow root [`AGENTS.md`](../AGENTS.md) and [`conformance/semantics.md`](../conformance/semantics.md).

- **100% Safe SIMD via `fearless_simd`**: `rust/stria` enforces `#![forbid(unsafe_code)]` and `#![no_std]` + `alloc` compatibility, dispatching 16B `TagHeader` scans via `fearless_simd::Level`.
- **Single probing authority (`InternTable`)**: `InternTable` (`64B` `IndexedGroup`: 12 `h2` control tags + 32-bit self-healing `OverflowFilter` + 12 `u32` indices) is the single probing engine shared by external-arena hash-consing, `FlatMap`, `FlatSet`, `OrderedMap`, and `OrderedSet`.
