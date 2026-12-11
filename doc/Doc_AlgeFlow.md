# AlgeFlow 模块技术文档

**AlgeFlow** 是一个基于 **C++23** 的实时稀疏数值代数接口库，面向「**Host 端动态构型组装 + Target 端静态零堆分配计算**」两阶段架构，用于衔接上层优化求解器（如 `COptRT`）与底层稀疏线性代数库（如 `SuiteSparse`）。

```mermaid
flowchart LR
    subgraph Host["Host 端：动态组装与压缩"]
        direction LR
        H1["DsMatSttc / Eigen / CSCView"] --> H2["SpMatMtbl (COO Triplets + BlkMap)"]
        H2 -->|"setFromTriplets()"| H3["CSC 数组 + EleMap (idxCSC_)"]
    end

    subgraph Target["Target 端：静态零堆计算"]
        direction LR
        T1["SpMatSttc / DsMatSttc"] --> T2["CSCView / Mat2DColView / VecView"]
        T2 --> T3["BLAS (Level 1 / 2 / 3)"]
    end

    H3 -.->|"映射表 / 静态构型"| T1
```

| 文件 | 核心组件 | 职责说明 |
| :--- | :--- | :--- |
| [CSCView.h](../include/CSCView.h) | `CSCView`、`CSCViewConst` | 非拥有 CSC 稀疏矩阵视图 |
| [SparseMatrix.hpp](../include/SparseMatrix.hpp) | `SpMatMtbl`、`SpMatSttc`、`IdentMatMtbl` | COO 动态分块组装、CSC 压缩、静态零堆稀疏存储 |
| [BLAS.hpp](../include/BLAS.hpp) | `Mat2DColView`、`VecView`、L1/L2/L3 内核 | Header-Only 稠密/稀疏 BLAS 算子与视图别名 |
| [DenseMatrix.hpp](../include/DenseMatrix.hpp) | `DsMatSttc` | 编译期定长、列主序静态稠密矩阵 |
| [PrintMatrix.hpp](../include/PrintMatrix.hpp) | `print_*` 系列工具函数 | 稀疏结构、CSC 对齐表与块映射可视化调试（实现于 [PrintMatrix.cpp](../src/PrintMatrix.cpp)） |
| [AlgeFlow.cppm](../src/AlgeFlow.cppm) | `export module AlgeFlow` | C++23 模块导出入口 |

---

## 一、背景知识：CSC 压缩稀疏列格式

### 1.1 定义与存储结构

**CSC（Compressed Sparse Column，压缩稀疏列）** 是一种按**列主序**压缩存储稀疏矩阵的标准格式。对于一个包含 $\text{nnz}$ 个非零元素的 $m \times n$ 矩阵 $A$，CSC 仅用三个 0-based 一维数组完整描述矩阵：

1. **`values[nnz]`**：按列从左到右（列号 $0 \to n-1$）、列内按行号升序排列的所有非零元素数值。
2. **`rowIdx[nnz]`**：与 `values` 一一对应，记录每个非零元素所在的行索引 $r \in [0, m)$。
3. **`colPtr[n + 1]`**：列起始偏移指针数组，规定第 $j$ 列（$0 \le j < n$）在 `values` 和 `rowIdx` 中的存储区间为半开区间 $[\text{colPtr}[j], \text{colPtr}[j+1])$。

关键性质：
- 边界条件：$\text{colPtr}[0] = 0$，$\text{colPtr}[n] = \text{nnz}$；
- 第 $j$ 列的非零元数量为 $\text{colPtr}[j+1] - \text{colPtr}[j]$；
- **空列判定**：若第 $j$ 列全为零，则 $\text{colPtr}[j] = \text{colPtr}[j+1]$。

### 1.2 直观示例

以如下 $3 \times 4$ 矩阵（$\text{nnz} = 6$，第 2 列为全零列）为例：

$$
A = \begin{bmatrix}
1 & 0 & 0 & 4 \\
0 & 2 & 0 & 0 \\
3 & 5 & 0 & 6
\end{bmatrix}
$$

按列扫描非零元素后，其 CSC 三元组数组如下：

- `values = [1, 3, 2, 5, 4, 6]`
- `rowIdx = [0, 2, 1, 2, 0, 2]`
- `colPtr = [0, 2, 4, 4, 6]`

各列索引区间对应关系：

| 列号 $j$ | `colPtr` 区间 | 切片下标 `p` | `rowIdx[p]` | `values[p]` | 说明 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | `[0, 2)` | 0, 1 | 0, 2 | 1, 3 | $A_{0,0}=1,\; A_{2,0}=3$ |
| 1 | `[2, 4)` | 2, 3 | 1, 2 | 2, 5 | $A_{1,1}=2,\; A_{2,1}=5$ |
| 2 | `[4, 4)` | 空 | — | — | **空列**（$\text{colPtr}[2] = \text{colPtr}[3] = 4$） |
| 3 | `[4, 6)` | 4, 5 | 0, 2 | 4, 6 | $A_{0,3}=4,\; A_{2,3}=6$ |

### 1.3 规范性约束（Canonical CSC）

在 `AlgeFlow` 及 `SuiteSparse` 等数值库中，标准 CSC 格式需满足：
- **列内有序且唯一**：同一列中 `rowIdx` 严格单调递增，不允许存在重复 `(row, col)` 坐标（重复项需在压缩阶段累加合并）；
- **指针单调非递减**：$\text{colPtr}[0] \le \text{colPtr}[1] \le \dots \le \text{colPtr}[n]$；
- **显式零元占位**：实时场景下允许在拓扑中保留数值暂为 `0` 的槽位（由 `SpMatMtbl::Triplet::isHld` 控制），以维持运行期稀疏结构固定。

### 1.4 COO / CSC / CSR 对比与选型

| 格式 | 核心数组 | 空间复杂度 | 访存优势 | 动态增删 | 在 AlgeFlow 中的定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **COO**（三元组） | `(row, col, val)` | $3 \cdot \text{nnz}$ | 无 | 极易追加 | `SpMatMtbl` 组装期暂存块拼接与单元素插入 |
| **CSC**（压缩列） | `values, rowIdx, colPtr` | $2 \cdot \text{nnz} + n + 1$ | 按列连续扫描 | 困难（需重建） | 最终压缩存储、SpMV/SpMVT 及对接 `SuiteSparse` |
| **CSR**（压缩行） | `values, colIdx, rowPtr` | $2 \cdot \text{nnz} + m + 1$ | 按行连续扫描 | 困难（需重建） | 未使用（列主序生态统一采用 CSC） |

---

## 二、非拥有视图层（Views）

AlgeFlow 通过轻量级非拥有视图将**内存容器**与 **BLAS 算法**解耦，实现零拷贝传参，并可直接桥接 `std::array`、`std::vector` 及列主序 `Eigen::Matrix`。

| 视图类型 | 定义位置 | 底层类型 / 关键成员 | 特性与用途 |
| :--- | :--- | :--- | :--- |
| `CSCView<T>` | [CSCView.h](../include/CSCView.h) | `rows, cols, nnz`, `T* values`, `const size_t* rowIdx`, `const size_t* colPtr` | 数值可写、拓扑只读；支持 `is_valid()` 校验及隐式转换为 `CSCViewConst<T>` |
| `CSCViewConst<T>` | [CSCView.h](../include/CSCView.h) | `rows, cols, nnz`, `const T* values`, `const size_t* rowIdx`, `const size_t* colPtr` | 只读稀疏视图，作为 `gemvSp`、`gemvTSp` 及块插入接口的标准入参 |
| `Mat2DColView<T>` | [BLAS.hpp](../include/BLAS.hpp) | `std::mdspan<T, std::dextents<size_t, 2>, std::layout_left>` | 动态二维**列主序**可写稠密视图（如 `gemm` 输出 `C`） |
| `Mat2DColViewConst<T>` | [BLAS.hpp](../include/BLAS.hpp) | `std::mdspan<const T, std::dextents<size_t, 2>, std::layout_left>` | 动态二维**列主序**只读稠密视图（兼容 `DsMatSttc::view()` 与 Eigen） |
| `VecView<T>` | [BLAS.hpp](../include/BLAS.hpp) | `std::span<T>` | 一维可写连续向量视图 |
| `VecViewConst<T>` | [BLAS.hpp](../include/BLAS.hpp) | `std::span<const T>` | 一维只读连续向量视图 |

---

## 三、稀疏矩阵模块（`SparseMatrix.hpp`）

### 3.1 双轨设计：`SpMatMtbl` 与 `SpMatSttc`

| 维度 | `SpMatMtbl<T>`（可变稀疏矩阵） | `SpMatSttc<T, Rows, Cols, NNZ, NumBlk>`（静态稀疏矩阵） |
| :--- | :--- | :--- |
| **定位阶段** | Host 端预计算 / 构型组装期 | Target 端实时运行期 |
| **底层容器** | `std::vector`（COO + CSC + `BlkMap`） | `std::array`（固定大小 CSC + 扁平 `BlkMap`/`EleMap`） |
| **堆内存分配** | 允许动态扩容 | **零堆分配**（尺寸与非零元数编译期确定） |
| **核心能力** | 块插入、转置插入、相对堆叠、Triplet 变换、CSC 压缩 | `view()` 提供 `CSCView`、`setZero()` 数值清零 |
| **映射结构** | 每个 `BlkMap` 持有独立 `std::vector<EleMap>` | 所有子块共享定长 `elemap_[NNZ]`，按 `offsetelemap_` 切片 |

### 3.2 可变稀疏矩阵 `SpMatMtbl<T>`

#### 核心数据结构与块映射追踪

`SpMatMtbl<T>` 在组装期同时维护三元组列表 `triplets_` 与块映射表 `blkmap_`，压缩后生成 CSC 数组 `values_`、`colPtr_`、`rowIdx_`：

1. **`Triplet`**：`{size_t row, col; T value; bool isHld; size_t blkId; size_t idxCSCLcl;}`
   - **`isHld`（拓扑占位标志）**：由 `addElem`、`addBlkMtrx`、`stack` 插入时默认置为 `true`。只要 `isHld == true`，即便元素当前数值为 `0`，在 `setFromTriplets()` 时也不会被阈值 `epsilon` 裁剪，从而为在线求解器保留固定的稀疏槽位。
   - **`blkId` / `idxCSCLcl`**：记录该三元组所属子块编号及块内局部存储序号，压缩后用于回填全局索引。
2. **`BlkMap` 与 `BlkMap::EleMap`**：
   - `BlkMap` 记录子块在全局矩阵中的起点 `(rStrt_, cStrt_)`、尺寸 `(rows_, cols_)`、非零元数 `nnz_`、转置标志 `isTrsp_` 及全局偏移 `offsetelemap_`。
   - `EleMap` 记录元素在子块内的局部坐标 `(idxRLcl_, idxCLcl_)` 及其在整矩阵压缩数组中的全局位置 **`idxCSC_`**（未压缩或被过滤时为 `SIZE_MAX`）。上层求解器（如 `COptRT` 刷新 KKT 矩阵）可借助该映射在运行期按 $O(1)$ 索引更新数值。

#### 构造与块组装接口

| 方法签名 | 功能说明 | 越界 / 映射行为 |
| :--- | :--- | :--- |
| `constexpr SpMatMtbl(size_t r = 0, size_t c = 0)` | 构造指定行列数的空可变稀疏矩阵 | `isSrt_ = false` |
| `constexpr void addElem(size_t r, size_t c, T v)` | 插入单元素常量（`isHld = true`） | 越界抛 `std::out_of_range`；`blkId = SIZE_MAX`（不计入 `blkmap_`） |
| `void addBlkMtrx(size_t rStrt, size_t cStrt, Mat2DColViewConst<T> mat, bool isSp, T epsilon = 1e-6)` | 在 `(rStrt, cStrt)` 插入稠密块 | 列主序扫描；`isSp=true` 时仅保留 `\|v\| > epsilon`；越界抛异常并注册 `BlkMap` |
| `void addBlkMtrx(size_t rStrt, size_t cStrt, CSCViewConst<T> smat)` | 在 `(rStrt, cStrt)` 插入 CSC 稀疏块 | 校验 `smat.is_valid()`，越界抛异常并注册 `BlkMap` |
| `void addBlkMtrxTrsp(size_t rStrt, size_t cStrt, CSCViewConst<T> smat)` | 在 `(rStrt, cStrt)` 插入 CSC 块的转置 | 按 `(rStrt + col, cStrt + row)` 写入，注册 `BlkMap(..., isTrsp = true)` |
| `void stack(Mat2DColViewConst<T> mat, ConcatMode catmode, bool isSp, T epsilon = 1e-6)` | 将稠密块按 `catmode` 相对拼接并自动扩张维度 | 注册新 `BlkMap`；`isSp=true` 时按 `epsilon` 过滤 |
| `void stack(CSCViewConst<T> smat, ConcatMode catmode)` | 将 CSC 稀疏块按 `catmode` 相对拼接并自动扩张维度 | 校验 `smat.is_valid()` 并注册新 `BlkMap` |
| `void stack(SpMatMtbl<T>&& mat, ConcatMode catmode)` | 合并另一个 `SpMatMtbl` 右值 | 平移并接管 `mat.blkmap_` 与 `mat.triplets_`，随后清空 `mat` |
| `template<typename Fn> requires std::invocable<Fn&, Triplet&> void transformTriplets(Fn& fn, bool rebuildCSC = true, T epsilon = 1e-6)` | 对所有三元组执行自定义变换 | 置 `isSrt_ = false`；`rebuildCSC=true` 时立即重压缩 |
| `IdentMatMtbl<T>(size_t dims, T eleval = T(1.0))` | 构造 `dims × dims` 标量对角阵（自由函数，定义于 [SparseMatrix.hpp](../include/SparseMatrix.hpp)） | 内部以 CSC 对角块构建并已调用 `setFromTriplets()` |

#### 五种相对拼接模式（`ConcatMode`）

设当前矩阵尺寸为 $M_{\text{old}} \times N_{\text{old}}$，待拼接子块尺寸为 $m \times n$：

| 枚举值 | 相对位置 | 自身平移 (`shift`) | 新块全局起点 `(rStrt, cStrt)` | 拼接后矩阵尺寸 |
| :--- | :--- | :--- | :--- | :--- |
| `ConcatMode::Rght` | 右侧水平拼接 | 无 | $(0,\; N_{\text{old}})$ | $\max(M_{\text{old}}, m) \times (N_{\text{old}} + n)$ |
| `ConcatMode::Bttm` | 底部垂直拼接 | 无 | $(M_{\text{old}},\; 0)$ | $(M_{\text{old}} + m) \times \max(N_{\text{old}}, n)$ |
| `ConcatMode::BttmRght` | 右下对角拼接 | 无 | $(M_{\text{old}},\; N_{\text{old}})$ | $(M_{\text{old}} + m) \times (N_{\text{old}} + n)$ |
| `ConcatMode::TopRght` | 右上角对角拼接 | 自身**下移** $m$ 行 | $(0,\; N_{\text{old}})$ | $(M_{\text{old}} + m) \times (N_{\text{old}} + n)$ |
| `ConcatMode::BttmLft` | 左下角对角拼接 | 自身**右移** $n$ 列 | $(M_{\text{old}},\; 0)$ | $(M_{\text{old}} + m) \times (N_{\text{old}} + n)$ |

> [!NOTE]
> `TopRght` 与 `BttmLft` 调用内部 `shift()` 时会同步平移已有 `blkmap_` 的起点与 `triplets_` 的坐标，确保历史块映射在扩张后依然正确。

#### CSC 压缩流程：`setFromTriplets(T epsilon = 1e-6)`

1. **列主序排序**：按 `col` 升序、同列按 `row` 升序对 `triplets_` 排序。
2. **单趟压缩与映射回填**：
   - 清空旧 CSC 数组，若 `triplets_` 为空则直接返回；否则分配 `colPtr_(n_ + 1, 0)`；
   - 推进 `curCol` 至当前 `elem.col`，自动补齐中间空列的 `colPtr_`；
   - 若当前列已有元素且末尾行号等于 `elem.row`，直接将 `elem.value` 累加至 `values_.back()`（合并重复坐标，并严格限定在同一列内防止跨列误合）；
   - 否则当 `elem.isHld == true || std::abs(elem.value) > epsilon` 时压入新元素，记录 `idxCSC`；
   - 若 `elem.blkId != SIZE_MAX && idxCSC != SIZE_MAX`，将 `idxCSC` 回填至 `blkmap_[elem.blkId].elemap_[elem.idxCSCLcl].idxCSC_`。
3. **尾部补齐**：将末尾剩余空列的 `colPtr_` 补齐为 `values_.size()`，置 `isSrt_ = true`。

#### 状态读取与视图接口

- **尺寸与计数**：`rows()`, `cols()`, `nonZeros()`, `getSizeTriplets()`, `getSizeBlkmap()`
- **底层数组与映射**：`values()`, `colPtr()`, `rowIdx()`, `blkmap()`、`tripletsView()`（非常量调用会重置 `isSrt_ = false`）
- **CSC 视图**：`view()`（返回 `CSCView<T>` 或 `CSCViewConst<T>`）

---

### 3.3 静态稀疏矩阵 `SpMatSttc<T, Rows, Cols, NNZ, NumBlk>`

`SpMatSttc` 专为 Target 端实时运行设计，模板参数在编译期固定矩阵维度（`static_assert(Rows > 0 && Cols > 0)`）、非零元总数 `NNZ` 与子块数量 `NumBlk`：

- **全静态内存布局**（私有 `std::array` 成员）：
  - CSC 数据：`values_[NNZ]`、`rowIdx_[NNZ]`、`colPtr_[Cols + 1]`；
  - 扁平映射表：`blkmap_[NumBlk]` 与 `elemap_[NNZ]`（所有子块的 `EleMap` 连续拼接存放于 `elemap_`，由各 `BlkMap` 的 `offsetelemap_` 与 `nnz_` 切片定位）。
- **运行期接口**：
  - `constexpr CSCView<T> view()` / `constexpr CSCViewConst<T> view() const`：零拷贝导出视图，直接传入 `gemvSp`、`gemvTSp` 或底层求解器；
  - `constexpr void setZero()`：仅将 `values_` 清零，保留 `rowIdx_`、`colPtr_` 与块映射结构。

> [!NOTE]
> `SpMatSttc` 的内部数组成员为静态代码生成（Stage 1 Codegen）与静态实例化设计，当前头文件仅开放 `view()` 与 `setZero()` 公共访问接口。

---

## 四、BLAS 数值计算内核（`BLAS.hpp`）

### 4.1 设计特性

- **Header-Only 泛型模板**：仅依赖 C++23 标准库（`<span>`、`<mdspan>`、`<cmath>`、`<algorithm>`）与 `CSCView.h`，零外部依赖（`src/BLAS.cpp` 已弃用）。
- **视图驱动与边界检查**：统一接收 `VecView` / `Mat2DColView` / `CSCViewConst`，所有向量/矩阵运算在 Debug 模式下通过 `assert` 校验维度匹配。
- **标量短路优化 & `constexpr`**：Level 2/3 全部声明为 `constexpr`；内置 `alpha == 0`、`beta == 0`、`beta == 1` 短路分支以减少冗余乘加。

### 4.2 BLAS Level 1（向量-向量，$O(n)$）

| 函数 | 签名概要 | 数学定义 | 特殊逻辑与说明 |
| :--- | :--- | :--- | :--- |
| `fill` | `fill(VecView<T> x, T val)` | $x_i \leftarrow \text{val}$ | 底层调用 `std::fill` |
| `copy` | `copy(VecViewConst<T> x, VecView<T> y)` | $y \leftarrow x$ | 校验 `x.size() == y.size()` |
| `scal` | `scal(T alpha, VecView<T> x)` | $x \leftarrow \alpha x$ | `alpha == 0` 时填充零；`alpha == 1` 时跳过 |
| `axpy` | `axpy(T alpha, VecViewConst<T> x, VecView<T> y)` | $y \leftarrow \alpha x + y$ | `alpha == 0` 时直接返回 |
| `dot` | `T dot(VecViewConst<T> x, VecViewConst<T> y)` | $x^T y = \sum_i x_i y_i$ | 返回标量内积 |
| `nrm2` | `T nrm2(VecViewConst<T> x)` | $\|x\|_2 = \sqrt{\sum_i x_i^2}$ | 欧几里得范数（$L_2$） |
| `asum` | `T asum(VecViewConst<T> x)` | $\|x\|_1 = \sum_i \|x_i\|$ | 绝对值和范数（$L_1$） |
| `iamax` | `size_t iamax(VecViewConst<T> x)` | $\arg\max_i \|x_i\|$ | 0-based 最大绝对值下标；空向量返回 `0` |

### 4.3 BLAS Level 2（矩阵-向量）

默认参数统一为 `T alpha = T(1.0), T beta = T(0.0)`：

| 函数 | 矩阵输入 | 数学公式 | 复杂度 | 访存模式与优化策略 |
| :--- | :--- | :--- | :---: | :--- |
| `gemv` | `Mat2DColViewConst<T> A` | $y \leftarrow \alpha A x + \beta y$ | $O(mn)$ | **AXPY 列线性组合**：外层遍历列 `idxC`，内层沿列 `A[:, idxC]` 连续步长-1 累加至 `y` |
| `gemvT` | `Mat2DColViewConst<T> A` | $y \leftarrow \alpha A^T x + \beta y$ | $O(mn)$ | **沿列点积**：对每一列 `A[:, idxC]` 与 `x` 连续求内积后写入 `y[idxC]` |
| `gemvSp` | `CSCViewConst<T> A` | $y \leftarrow \alpha A x + \beta y$ | $O(m + \text{nnz})$ | **CSC 散射累加**：仅遍历非零切片 `[colPtr[c], colPtr[c+1])`，按 `rowIdx` 散射更新 `y` |
| `gemvTSp` | `CSCViewConst<T> A` | $y \leftarrow \alpha A^T x + \beta y$ | $O(n + \text{nnz})$ | **CSC 聚集点积**：无需显式转置 $A$，按列顺序读取 `values` 与 `x[rowIdx]` 点积后写入 `y[c]` |

### 4.4 BLAS Level 3（矩阵-矩阵）

```cpp
template<typename T>
constexpr void gemm(Mat2DColViewConst<T> A, Mat2DColViewConst<T> B, Mat2DColView<T> C,
                    T alpha = T(1.0), T beta = T(0.0));
```

- **计算公式**：$C \leftarrow \alpha A B + \beta C$，其中 $A \in \mathbb{R}^{I \times K}$、$B \in \mathbb{R}^{K \times J}$、$C \in \mathbb{R}^{I \times J}$，时间复杂度 $O(IJK)$。
- **列主序循环优化（`j -> k -> i`）**：
  - `beta` 预处理通过 `C.data_handle()` 线性遍历完成；
  - 外层 `idxj`（$B, C$ 的列）、中层 `idxk`（提前缓存标量 `alpha * B[idxk, idxj]`）、内层 `idxi` 执行 `C[idxi, idxj] += alphaBkj * A[idxi, idxk]`。
  - 最内层 `idxi` 对列主序矩阵 `A` 的第 `idxk` 列与 `C` 的第 `idxj` 列均实现**连续步长-1（stride-1）访存**，显著提升 L1 缓存命中率并便于编译器自动向量化。

### 4.5 调用注意事项

1. **显式指定模板参数**：`VecView<T>`（`std::span<T>`）和 `Mat2DColView<T>`（动态 `dextents` `mdspan`）属于类型别名，传入 `std::array`、`std::vector` 或 `DsMatSttc::view()`（静态 `extents`）时，隐式转换不参与模板参数推导，需显式写出类型实参（如 `gemv<double>(matA.view(), x, y)`、`gemvSp<double>(csc, x, y)`）。
2. **与 Eigen 零拷贝互操作**：Eigen 默认采用列主序存储，可直接构造 `Mat2DColViewConst<double>(eigMat.data(), eigMat.rows(), eigMat.cols())` 传入 `gemv` / `gemm` / `addBlkMtrx` / `stack`。

---

## 五、稠密静态矩阵与调试工具

### 5.1 静态稠密矩阵 `DsMatSttc<T, Rows, Cols>`（[DenseMatrix.hpp](../include/DenseMatrix.hpp)）

- **静态列主序存储**：内部封装 `std::array<T, Rows * Cols> values_{}`（`static_assert(Rows > 0 && Cols > 0)`）。
- **C++23 多维下标访问**：支持 `mat[r, c]`（编译期/运行期 `constexpr`，底层映射为 `values_[c * Rows + r]`）。
- **视图导出**：`view()` 返回 `std::mdspan<T, std::extents<size_t, Rows, Cols>, std::layout_left>`（及其 `const` 重载），可直接桥接 BLAS 内核。

### 5.2 稀疏矩阵调试打印工具（[PrintMatrix.hpp](../include/PrintMatrix.hpp)）

以下函数面向 `const SpMatMtbl<double>&`（内部借助 Eigen 渲染二维视图，仅用于 Host 端调试）：

| 函数 | 输出内容 |
| :--- | :--- |
| `print_spmatmtbl_info(mat)` | 矩阵维度、非零元数与稀疏率、子块摘要表及简化二维块布局网格 |
| `print_csc_aligned(mat)` | 对齐打印 `colPtr` 数组及逐列拆解的 `CSC Index`、`Row Index`、`Value` |
| `print_blkmap_mapping(mat)` | 逐块输出 `Local (r, c) -> World (r, c) -> csc[idxCSC] -> Value` 完整映射链 |
| `print_dense_view(mat)` | 将 CSC 还原为完整二维数值矩阵网格（零元显示为 `.`） |

---

## 六、快速上手示例

以下示例演示通过 `SpMatMtbl` 分块拼接并压缩为 CSC 后，执行稀疏 BLAS 乘法的完整流程（可参见 [tst_AlgeFlow.cpp](../test/tst_AlgeFlow.cpp)）：

```cpp
#include <array>
#include <vector>
import AlgeFlow;

using namespace AlgeFlow;

int main() {
    // 1. 构建 2x2 静态稠密块 (列主序)
    DsMatSttc<double, 2, 2> blk0;
    blk0[0, 0] = 2.0; blk0[0, 1] = 0.0;
    blk0[1, 0] = 1.0; blk0[1, 1] = 3.0;

    // 2. Host 端动态装配 SpMatMtbl：放入 blk0 并右下角拼接 2x2 单位阵 (CSCViewConst)
    SpMatMtbl<double> mat(2, 2);
    mat.addBlkMtrx(0, 0, blk0.view(), /*isSp=*/true, /*epsilon=*/1e-6);

    std::array<double, 2> eye_vals{1.0, 1.0};
    std::array<std::size_t, 2> eye_rows{0, 1};
    std::array<std::size_t, 3> eye_cols{0, 1, 2};
    CSCViewConst<double> eye2{2, 2, 2, eye_vals.data(), eye_rows.data(), eye_cols.data()};
    mat.stack(eye2, SpMatMtbl<double>::ConcatMode::BttmRght);

    // 3. COO 排序并压缩为 CSC，同时生成 BlkMap -> idxCSC_ 映射
    mat.setFromTriplets();

    // 4. 通过 CSCViewConst 执行稀疏 BLAS: y = A * x, y_t = A^T * y
    CSCViewConst<double> csc = mat.view();
    std::array<double, 4> x{1.0, 1.0, 1.0, 1.0};
    std::array<double, 4> y{};
    std::array<double, 4> y_t{};

    gemvSp<double>(csc, x, y, 1.0, 0.0);
    gemvTSp<double>(csc, y, y_t, 1.0, 0.0);

    // 5. Level 1 向量运算: y_t = y_t - y, 计算 ||y_t||_2
    axpy<double>(-1.0, y, y_t);
    double diff_norm = nrm2<double>(y_t);
    return diff_norm >= 0.0 ? 0 : 1;
}
```
