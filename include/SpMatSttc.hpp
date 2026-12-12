#pragma once

#include <array>
#include <cassert>
#include <cstddef>

#include "CSCView.h"
#include "BLAS.hpp"

namespace AlgeFlow {
using std::size_t;

/* define a static structure sparse matrix from SpMatMtbl.setFromTriplets precomputaion in compile-time */
/* Only used in read/write and calculation in runtime */
/* nested datatype */
struct BlkMap {
    size_t rStrt_, cStrt_;        // starting coordinates in full matrix
    size_t rows_, cols_;          // size of block matrix
    size_t nnz_;                  // nnz
    bool isTrsp_;                 // transpose flag of block matrix
    size_t offsetelemap_;         // from offset to offset+nnz in elemap_
};

struct EleMap {
    size_t idxRLcl_, idxCLcl_;    // local coordinate of elements in block matrix
    size_t idxCSC_;
};

struct SpMatTopo {
    static constexpr size_t m_ = 0U;         // Row
    static constexpr size_t n_ = 0U;         // Column
    static constexpr size_t nnz_ = 0U;       // non-zero values
    static constexpr size_t numBlk_ = 0U;    // number of block matrices
    // whether matrix's values_ is permutated against original blkid_ and elemap_;
    static constexpr bool isPerm_ = false;

    static constexpr std::array<size_t, nnz_>      rowIdx_{};
    static constexpr std::array<size_t, n_ + 1>    colPtr_{0};
    static constexpr std::array<BlkMap, numBlk_>   blkmap_{ /*...*/ };    // block matrix's map
    static constexpr std::array<EleMap, nnz_>      elemap_{ /*...*/ };    // elemap by local CSC index
};

template<typename T, typename Topo>
class SpMatSttc {
public:
    static constexpr size_t m_      = Topo::m_;
    static constexpr size_t n_      = Topo::n_;
    static constexpr size_t nnz_    = Topo::nnz_;
    static constexpr size_t numBlk_ = Topo::numBlk_;
    static constexpr bool   isPerm_ = Topo::isPerm_;

    // view
    constexpr CSCView<T> view() {
        return CSCView<T>{
            m_, n_, nnz_,
            values_.data(), Topo::rowIdx_.data(), Topo::colPtr_.data() };
    }
    constexpr CSCViewConst<T> view() const {
        return CSCViewConst<T>{
            m_, n_, nnz_,
            values_.data(), Topo::rowIdx_.data(), Topo::colPtr_.data() };
    }
    constexpr void setZero() {
        values_.fill(static_cast<T>(0));
    }

    constexpr std::array<T, Topo::nnz_>& values() noexcept { return values_; }
    constexpr const std::array<T, Topo::nnz_>& values() const noexcept { return values_; }

    void UpdBlkVal(size_t Blkid, CSCViewConst<T> Blk) {
        const size_t nnz_Blk = Topo::blkmap_[Blkid].nnz_;
        assert(Blk.nnz == nnz_Blk && "The nnz of input CSC view doesn't match the nnz of the block matrix.");

        const size_t offset = Topo::blkmap_[Blkid].offsetelemap_;
        for (size_t idx = 0U; idx < nnz_Blk; ++idx) {
            this->values_[ Topo::elemap_[offset + idx].idxCSC_ ] = Blk.values[idx];
        }
    }
    void UpdBlkVal(size_t Blkid, Mat2DColViewConst<T> Blk) {
        const size_t mRows = Blk.extent(0);
        const size_t nCols = Blk.extent(1);
        assert(mRows * nCols == Topo::blkmap_[Blkid].nnz_ && "The nnz of input dense matrix doesn't match the nnz of the block matrix.");

        // Column Major
        const size_t offset = Topo::blkmap_[Blkid].offsetelemap_;
        size_t idx = 0U;
        for (size_t idxC = 0U; idxC < nCols; ++idxC) {
            for (size_t idxR = 0U; idxR < mRows; ++idxR) {
                this->values_[ Topo::elemap_[offset + idx].idxCSC_ ] = Blk[idxR, idxC];
                ++idx;
            }
        }
    }

private:
    std::array<T, Topo::nnz_> values_{};             // value data
};

} // namespace AlgeFlow
