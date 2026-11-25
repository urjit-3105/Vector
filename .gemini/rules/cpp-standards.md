# Modern C++ & Anti-Slop Engineering Rules

## 1. Zero-Slop Implementation Standards
- **No Stubs or Placeholders:** Never commit `// TODO`, `// implement later`, `unimplemented!()`, or mock return values. Every function must be fully implemented with real logic.
- **No Superficial Comments:** Do not write comments that narrate syntax (e.g., `// increment i`). Comments are strictly reserved for:
  - Mathematical formulas (KaTeX / algorithmic invariants).
  - Memory alignment and hardware cache-line constraints.
  - SIMD vector register packing logic and instruction choices.
- **Zero Hallucinated Abstractions:** Prefer simple, concrete structs and functions over deeply nested inheritance hierarchies or premature design patterns.

## 2. Modern C++20 Idioms
- **Standard:** Use C++20 features (`std::span`, concepts, `constexpr`, structured bindings).
- **Memory Safety & Ownership:**
  - Strict RAII. No raw `new` or `delete`.
  - Use `std::unique_ptr` for exclusive ownership, or flat contiguous `std::vector` buffers.
  - Use `std::span<const float>` for zero-copy read-only views of vector embeddings.
- **Hardware Alignment:**
  - Vector buffers must be aligned to 64 bytes (`alignas(64)`) to enable unaligned-penalty-free AVX2 and AVX-512 vector loads.

## 3. SIMD & Kernel Portability
- **Dual-Path Execution:** Every SIMD-accelerated kernel (AVX2 / AVX-512) must have an exact scalar reference implementation for correctness cross-checking and fallback on non-x86 hardware.
- **Correctness First:** Floating-point math must maintain numerical stability (e.g., epsilon guard bands for division in cosine distance).

## 4. Verification & Testing
- Every data structure or distance metric must be accompanied by an automated test comparing results against the naive mathematical baseline.
- Code is only considered complete once compiled and passing via the test runner (`ctest` or direct test binary).
