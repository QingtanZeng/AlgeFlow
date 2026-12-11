# AlgeFlow

**AlgeFlow** is a **C++23** Real-time Sparse Numerical Algebra Interface built around a two-stage architecture—**dynamic assembly on Host + static real-time computation on Target**—bridging upper-level optimization solvers (e.g., `COptRT`) and low-level sparse linear algebra libraries (e.g., `SuiteSparse`).

> For detailed technical design and API reference, see [Doc_AlgeFlow.md](doc/Doc_AlgeFlow.md).

---

## Core Features Summary

- **CSC Format & Non-Owning Views**: Uses the standard 0-based CSC three-array representation (`values`, `rowIdx`, `colPtr`), decoupling containers from algorithms with zero-copy views: `CSCView` / `CSCViewConst`, `Mat2DColView` / `Mat2DColViewConst`, and `VecView` / `VecViewConst` (compatible with `std::array`, `std::vector`, and column-major Eigen matrices).
- **Dual-Track Sparse Matrices (`SparseMatrix`)**:
  - `SpMatMtbl<T>` (Host): Supports single-element insertion, dense/sparse sub-block placement, transposed block insertion, and 5 relative `ConcatMode` stacking modes via COO `Triplet`s; tracks `isHld` structural placeholders and `BlkMap` / `EleMap` mappings, then compresses into canonical CSC via `setFromTriplets()` while populating global `idxCSC_` indices.
  - `SpMatSttc<T, Rows, Cols, NNZ, NumBlk>` (Target): Fixed-size compile-time `std::array` storage with **zero heap allocation**, exposing runtime `view()` and `setZero()`.
- **Header-Only `BLAS` Kernels**: Zero external dependencies, `constexpr`-capable, with scalar short-circuit optimizations across:
  - Level 1: `fill`, `copy`, `scal`, `axpy`, `dot`, `nrm2`, `asum`, `iamax`;
  - Level 2: `gemv`, `gemvT`, `gemvSp`, `gemvTSp` (column-major contiguous access; computes $A^T x$ directly in CSC without explicit matrix transposition);
  - Level 3: `gemm` (column-major `j -> k -> i` loop ordering).
- **Static Dense Matrix & Debug Utilities**: Column-major `DsMatSttc<T, Rows, Cols>` (with C++23 `mat[r, c]` subscripting) and `PrintMatrix` utilities for inspecting sparsity, aligned CSC arrays, and block-to-global mappings.

---

## Directory Structure

| Path | Description |
| :--- | :--- |
| [include/CSCView.h](include/CSCView.h) | Non-owning CSC views (`CSCView`, `CSCViewConst`) |
| [include/SparseMatrix.hpp](include/SparseMatrix.hpp) | Dynamic assembly matrix `SpMatMtbl`, static matrix `SpMatSttc`, and `IdentMatMtbl` |
| [include/BLAS.hpp](include/BLAS.hpp) | Header-only BLAS L1/L2/L3 kernels and `Mat2DColView` / `VecView` aliases |
| [include/DenseMatrix.hpp](include/DenseMatrix.hpp) | Compile-time fixed-size column-major dense matrix `DsMatSttc` |
| [include/PrintMatrix.hpp](include/PrintMatrix.hpp) | Matrix structure and block-mapping print utilities (implemented in [src/PrintMatrix.cpp](src/PrintMatrix.cpp)) |
| [src/AlgeFlow.cppm](src/AlgeFlow.cppm) | C++23 module interface (`export module AlgeFlow`) |
| [test/tst_AlgeFlow.cpp](test/tst_AlgeFlow.cpp) | Unit tests for dense/sparse assembly and BLAS kernels |
| [doc/Doc_AlgeFlow.md](doc/Doc_AlgeFlow.md) | Full technical documentation (CSC background, API details, and examples) |

---

## Build & Test

Requirements: **CMake 3.28+**, **Clang / Clang++** (with **C++23** module support).

```bash
cmake -B build
cmake --build build
./build/tst_AlgeFlow
```

Import the C++23 module in your project:

```cpp
import AlgeFlow;
using namespace AlgeFlow;
```

---

## Further Reading

See [Doc_AlgeFlow.md](doc/Doc_AlgeFlow.md) for CSC format background and examples, `SpMatMtbl` / `SpMatSttc` internal mapping mechanics, `BLAS` optimization details, and complete quick-start code.
