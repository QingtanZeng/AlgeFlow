#ifndef ALGEFLOW_SPARSE_MATRIX_HPP
#define ALGEFLOW_SPARSE_MATRIX_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <array>
#include <type_traits>
#include <vector>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <cassert>
#include <utility>
#include <cmath>
#include <mdspan>
#include <concepts>
#include <functional>
#include <string>
#include <string_view>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "CSCView.h"
#include "DenseMatrix.hpp"
#include "BLAS.hpp"
#include "SpMatSttc.hpp"

namespace AlgeFlow {
using std::size_t;

using AlgeFlow::CSCView;
using AlgeFlow::CSCViewConst;
using AlgeFlow::Mat2DColView;
using AlgeFlow::Mat2DColViewConst;
using AlgeFlow::VecView;
using AlgeFlow::VecViewConst;
using AlgeFlow::fill;
using AlgeFlow::copy;
using AlgeFlow::scal;
using AlgeFlow::axpy;
using AlgeFlow::dot;
using AlgeFlow::nrm2;
using AlgeFlow::gemvSp;
using AlgeFlow::gemvTSp;

/*define mutable structure sparse matrix for precomputaion in compile-time using COO */
/*Only used in block matrix concatenation, rather than read/write and calculation*/
template<typename T>
class SpMatMtbl{
public:
    /*Enum*/
    enum class ConcatMode:uint8_t{Rght, Bttm, BttmRght, TopRght, BttmLft};
    enum class DrctShift:uint8_t{Rght, Down};
    /*nested datatype*/
    struct Triplet{
        size_t row, col;
        T value;
        bool isHld = false;
        size_t blkId = SIZE_MAX;
        size_t idxCSCLcl = SIZE_MAX;       // local CSC index in block matrix

        Triplet(size_t r, size_t c, T v, bool hld=true, size_t bId=SIZE_MAX, size_t IdxLcl=SIZE_MAX) 
                    : row(r), col(c), value(v), isHld(hld), blkId(bId), idxCSCLcl(IdxLcl){}
    };
    struct BlkMap{
        size_t rStrt_, cStrt_;        // starting coordinates in full matrix
        size_t rows_, cols_;          // size of block matrix
        size_t nnz_;                  // nnz
        bool isTrsp_;                 // transpose flag of block matrix

        size_t offsetelemap_;         // from offset to offset+nnz in elemap_
        std::string name_;            // block matrix name (default "B_<blkId>")
        bool hasCustomName_{false};   // whether name_ was explicitly supplied
        struct EleMap{
            size_t idxRLcl_, idxCLcl_;    // local coordinate of elements in block matrix
            size_t idxCSC_;           // wolrd coordinate in full matrix
        };
        std::vector<EleMap> elemap_;        // elemap by local CSC index

        BlkMap(size_t rS, size_t cS, size_t r, size_t c, size_t offset,
                size_t nnz=0, bool isTrsp=false,
                std::string name={}, bool hasCustomName=false)
                : rStrt_(rS), cStrt_(cS), rows_(r), cols_(c), nnz_(nnz),
                  isTrsp_(isTrsp), offsetelemap_(offset),
                  name_(std::move(name)), hasCustomName_(hasCustomName){
            elemap_.reserve(nnz_);
        }
    };

    /*public variables*/
    size_t m_ ;     // Row
    size_t n_ ;     // Column
    // size_t nnz_ = 0;   // non-zero values, only used in SpMatSttc
    /*Constructor & Destructor*/
    constexpr SpMatMtbl(size_t r=0, size_t c=0) : m_(r), n_(c), isSrt_(false){}
    ~SpMatMtbl() = default;

    /*Read Class states or data*/
    constexpr size_t getSizeTriplets() const { return triplets_.size(); } 
    constexpr size_t getSizeBlkmap() const { return blkmap_.size(); } 
    constexpr size_t rows() const { return m_; }
    constexpr size_t cols() const { return n_; }
    constexpr size_t nonZeros() const { return values_.size(); }
    constexpr bool isPerm() const { return isPerm_; }
    constexpr void setPerm(bool perm) noexcept { isPerm_ = perm; }
    const std::vector<T>& values() const { return values_; }
    const std::vector<size_t>& colPtr() const { return colPtr_; }
    const std::vector<size_t>& rowIdx() const { return rowIdx_; }
    const std::vector<BlkMap>& blkmap() const { return blkmap_; }

    CSCView<T> view(){
        return CSCView<T>{
            m_, n_, values_.size(),
            values_.data(), rowIdx_.data(), colPtr_.data() };
    }
    CSCViewConst<T> view() const {
        return CSCViewConst<T>{
            m_, n_, values_.size(),
            values_.data(), rowIdx_.data(), colPtr_.data() };
    }

    /*Function: Add separate element, only for constant values, no mapping-tracked by BlkMap and EleMap */
    /* Consistency between Block Map and triples, addElem() is FORBIDDEN */
    // constexpr void addElem(size_t r, size_t c, T v){
    //     if (r>= m_ || c>= n_) throw std::out_of_range("Index out of bounds");
    //     triplets_.emplace_back(r, c, v, true);
    //     isSrt_ = false;
    // }

    /*Function: Add block matrix through dense or sparse matrix*/
    [[nodiscard]] size_t addBlkMtrx(size_t rStrt, size_t cStrt, Mat2DColViewConst<T> mat, 
                    bool isSp=true, T epsilon=1e-6, std::string_view name={}){
        assert(!this->isPerm_ && "Matrix has been pertmutated so block map is INVALID!");

        size_t mRows = mat.extent(0);
        size_t nCols = mat.extent(1);
        if( (rStrt + mRows > m_) || (cStrt + nCols > n_) ){
            throw std::out_of_range("Block matrix exceeds outer matrix bounds");
        }
        //register a new mapping 
        size_t blkId = blkmap_.size();
        size_t offsetelemap = 0;
        for(size_t idxBlk=0; idxBlk<blkId; ++idxBlk){
            offsetelemap += blkmap_[idxBlk].nnz_;
        }
        blkmap_.emplace_back(rStrt, cStrt, mRows, nCols, offsetelemap, mRows*nCols, false,
                             resolveBlkName(blkId, name), !name.empty());
        auto& blkmap = blkmap_.back();

        if(isSp==false)
            triplets_.reserve(triplets_.size() + mRows * nCols);
        else
            triplets_.reserve(triplets_.size() + (size_t)(0.1 * mRows * nCols) );
        // LOOP
        size_t idxCSCLcl = 0;
        for(size_t idxC = 0; idxC < nCols; ++idxC){ // Column Major
            for (size_t idxR=0; idxR < mRows; ++idxR) {
                bool flgKeep = !isSp || (std::abs(mat[idxR, idxC]) > epsilon) ;
                if(flgKeep){
                    triplets_.emplace_back(rStrt+idxR, cStrt+idxC, mat[idxR, idxC], true, blkId, idxCSCLcl);
                    blkmap.elemap_.emplace_back(typename BlkMap::EleMap{idxR, idxC, SIZE_MAX});
                    ++idxCSCLcl;
                }
            }
        }
        blkmap.nnz_ = idxCSCLcl;
        isSrt_ = false;

        return blkId;
    }

    [[nodiscard]] size_t addBlkMtrx(size_t rStrt, size_t cStrt, CSCViewConst<T> smat,
                    std::string_view name={}){
        assert(!this->isPerm_ && "Matrix has been pertmutated so block map is INVALID!");
        assert(smat.is_valid());

        size_t mRows = smat.rows;
        size_t nCols = smat.cols;
        size_t nnz = smat.nnz;
        if( (rStrt + mRows > m_) || (cStrt + nCols > n_) ){
            throw std::out_of_range("Block matrix exceeds outer matrix bounds");
        }

        //register a new mapping 
        size_t blkId = blkmap_.size();
        size_t offsetelemap = 0;
        for(size_t idxBlk=0; idxBlk<blkId; ++idxBlk){
            offsetelemap += blkmap_[idxBlk].nnz_;
        }
        blkmap_.emplace_back(rStrt, cStrt, mRows, nCols, offsetelemap, nnz, false,
                             resolveBlkName(blkId, name), !name.empty());
        auto& blkmap = blkmap_.back();

        triplets_.reserve(triplets_.size() + nnz);
        // LOOP
        size_t idxCSCLcl = 0;
        for(size_t idxC = 0; idxC < nCols; ++idxC){
            size_t colStart = smat.colPtr[idxC];
            size_t colEnd   = smat.colPtr[idxC + 1];
            for(size_t p = colStart; p < colEnd; ++p){
                size_t rLcl = smat.rowIdx[p];
                T val = smat.values[p];
                triplets_.emplace_back(rStrt + rLcl, cStrt + idxC, val, true, blkId, idxCSCLcl);
                blkmap.elemap_.emplace_back(typename BlkMap::EleMap{rLcl, idxC, SIZE_MAX});
                ++idxCSCLcl;
            }
        }
        isSrt_ = false;

        return blkId;
    }

    [[nodiscard]] std::vector<size_t> addBlkMtrx(size_t rStrt, size_t cStrt, const SpMatMtbl<T>& smat,
                    std::string_view name={}){
        assert(!this->isPerm_ && "Matrix has been pertmutated so block map is INVALID!");
        assert(!smat.isPerm_ && "Input matrix has been permuted so block map is INVALID!");

        size_t mRows = smat.rows();
        size_t nCols = smat.cols();
        if( (rStrt + mRows > m_) || (cStrt + nCols > n_) ){
            throw std::out_of_range("Block matrix exceeds outer matrix bounds");
        }

        //vector dilation
        this->triplets_.reserve(this->triplets_.size() + smat.getSizeTriplets());
        this->blkmap_.reserve(this->blkmap_.size() + smat.getSizeBlkmap());

        /* append block map */
        size_t offsetBlkId = this->blkmap_.size();      // append B.blkId at end of A
        size_t offsetelemap = 0;
        for(size_t idxBlk=0; idxBlk < offsetBlkId; ++idxBlk){       // calculating total nnz of A' block map
            offsetelemap += this->blkmap_[idxBlk].nnz_;
        }
        //blockid list
        std::vector<size_t> blkidlist;
        blkidlist.reserve(smat.getSizeBlkmap());
        const size_t numSubBlks = smat.blkmap_.size();
        for(size_t subIdx = 0; subIdx < numSubBlks; ++subIdx){
            const auto& blk = smat.blkmap_[subIdx];
            const size_t newBlkId = this->blkmap_.size();
            blkidlist.push_back(newBlkId);

            BlkMap blkCopy = blk;
            blkCopy.rStrt_ += rStrt;
            blkCopy.cStrt_ += cStrt;
            blkCopy.offsetelemap_ = offsetelemap;
            assignCopiedBlkName(blkCopy, newBlkId, subIdx, numSubBlks, name);
            for(auto& ele : blkCopy.elemap_){
                ele.idxCSC_ = SIZE_MAX;
            }
            offsetelemap += blkCopy.nnz_;
            this->blkmap_.emplace_back(std::move(blkCopy));
        }

        /* append triplets */
        for(const auto& trip: smat.triplets_){
            const size_t newBlkId = (trip.blkId == SIZE_MAX) ? SIZE_MAX : (trip.blkId + offsetBlkId);
            this->triplets_.emplace_back(trip.row + rStrt, trip.col + cStrt, trip.value, trip.isHld,
                    newBlkId, trip.idxCSCLcl);
        }

        isSrt_ = false;

        return blkidlist;
    }

    /* Function: Add block matrix's transposition through dense or sparse matrix */
    [[nodiscard]] size_t addBlkMtrxTrsp(size_t rStrt, size_t cStrt, CSCViewConst<T> smat,
                    std::string_view name={}){
        assert(!this->isPerm_ && "Matrix has been pertmutated so block map is INVALID!");
        assert(smat.is_valid());

        size_t mRows = smat.rows;
        size_t nCols = smat.cols;
        size_t nnz = smat.nnz;
        // ! Transposition
        if( (rStrt + nCols > m_) || (cStrt + mRows > n_) ){
            throw std::out_of_range("Block matrix exceeds outer matrix bounds");
        }

        //register a new mapping 
        size_t blkId = blkmap_.size();
        // ! Transposition
        size_t offsetelemap = 0;
        for(size_t idxBlk=0; idxBlk<blkId; ++idxBlk){
            offsetelemap += blkmap_[idxBlk].nnz_;
        }
        blkmap_.emplace_back(rStrt, cStrt, nCols, mRows, offsetelemap, nnz, true,
                             resolveBlkName(blkId, name), !name.empty());
        auto& blkmap = blkmap_.back();

        triplets_.reserve(triplets_.size() + nnz);
        // LOOP
        size_t idxCSCLcl = 0;
        for(size_t idxC = 0; idxC < nCols; ++idxC){
            size_t colStart = smat.colPtr[idxC];
            size_t colEnd   = smat.colPtr[idxC + 1];
            for(size_t p = colStart; p < colEnd; ++p){
                size_t rLcl = smat.rowIdx[p];
                T val = smat.values[p];
                // ! Transposition
                triplets_.emplace_back(rStrt + idxC, cStrt + rLcl, val, true, blkId, idxCSCLcl);
                blkmap.elemap_.emplace_back(typename BlkMap::EleMap{rLcl, idxC, SIZE_MAX});
                ++idxCSCLcl;
            }
        }
        isSrt_ = false;

        return blkId;
    }

    [[nodiscard]] std::vector<size_t> addBlkMtrxTrsp(size_t rStrt, size_t cStrt, const SpMatMtbl<T>& smat,
                    std::string_view name={}){
        assert(!this->isPerm_ && "Matrix has been pertmutated so block map is INVALID!");
        assert(!smat.isPerm_ && "Input matrix has been permuted so block map is INVALID!");

        size_t mRows = smat.rows();
        size_t nCols = smat.cols();
        // ! Transposition
        if( (rStrt + nCols > m_) || (cStrt + mRows > n_) ){
            throw std::out_of_range("Block matrix exceeds outer matrix bounds");
        }

        //vector dilation
        this->triplets_.reserve(this->triplets_.size() + smat.getSizeTriplets());
        this->blkmap_.reserve(this->blkmap_.size() + smat.getSizeBlkmap());

        /* append transposed block map */
        size_t offsetBlkId = this->blkmap_.size();
        size_t offsetelemap = 0;
        for(size_t idxBlk=0; idxBlk < offsetBlkId; ++idxBlk){
            offsetelemap += this->blkmap_[idxBlk].nnz_;
        }
        //blockid list
        std::vector<size_t> blkidlist;
        blkidlist.reserve(smat.getSizeBlkmap());
        const size_t numSubBlks = smat.blkmap_.size();
        for(size_t subIdx = 0; subIdx < numSubBlks; ++subIdx){
            const auto& blk = smat.blkmap_[subIdx];
            const size_t newBlkId = this->blkmap_.size();
            blkidlist.push_back(newBlkId);

            BlkMap blkCopy = blk;
            blkCopy.rStrt_ = rStrt + blk.cStrt_;
            blkCopy.cStrt_ = cStrt + blk.rStrt_;
            blkCopy.rows_  = blk.cols_;
            blkCopy.cols_  = blk.rows_;
            blkCopy.isTrsp_ = !blk.isTrsp_;
            blkCopy.offsetelemap_ = offsetelemap;
            assignCopiedBlkName(blkCopy, newBlkId, subIdx, numSubBlks, name);
            for(auto& ele : blkCopy.elemap_){
                ele.idxCSC_ = SIZE_MAX;
            }
            offsetelemap += blkCopy.nnz_;
            this->blkmap_.emplace_back(std::move(blkCopy));
        }

        /* append transposed triplets */
        for(const auto& trip: smat.triplets_){
            const size_t newBlkId = (trip.blkId == SIZE_MAX) ? SIZE_MAX : (trip.blkId + offsetBlkId);
            this->triplets_.emplace_back(rStrt + trip.col, cStrt + trip.row, trip.value, trip.isHld,
                    newBlkId, trip.idxCSCLcl);
        }

        isSrt_ = false;

        return blkidlist;
    }

    /*Function: Stack block matrix through dense or sparse matrix or SpMatMtbl*/
    [[nodiscard]] size_t stack(Mat2DColViewConst<T> mat, 
                ConcatMode catmode, bool isSp=true, T epsilon=1e-6, std::string_view name={}){
        assert(!this->isPerm_ && "Matrix has been pertmutated so block map is INVALID!");

        size_t mRows = mat.extent(0);
        size_t nCols = mat.extent(1);
        
        // move self matrix and determine concated matrix position
        auto [rStrt, cStrt] = ConcatMove(catmode, mRows, nCols);

        //register a new mapping 
        size_t blkId = blkmap_.size();
        size_t offsetelemap = 0;
        for(size_t idxBlk=0; idxBlk<blkId; ++idxBlk){
            offsetelemap += blkmap_[idxBlk].nnz_;
        }
        blkmap_.emplace_back(rStrt, cStrt, mRows, nCols, offsetelemap, mRows*nCols, false,
                             resolveBlkName(blkId, name), !name.empty());
        auto& blkmap = blkmap_.back();

        if(isSp==false)
            triplets_.reserve(triplets_.size() + mRows * nCols);
        else
            triplets_.reserve(triplets_.size() + (size_t)(0.1 * mRows * nCols) );
        // LOOP
        size_t idxCSCLcl = 0;
        for(size_t idxC = 0; idxC < nCols; ++idxC){ // Column Major
            for (size_t idxR=0; idxR<mRows; ++idxR) {
                bool flgKeep = !isSp || (std::abs(mat[idxR, idxC]) > epsilon) ;
                if(flgKeep){
                    triplets_.emplace_back(rStrt+idxR, cStrt+idxC, mat[idxR, idxC], true, blkId, idxCSCLcl);
                    blkmap.elemap_.emplace_back(typename BlkMap::EleMap{idxR, idxC, SIZE_MAX});
                    ++idxCSCLcl;
                }
            }
        }
        blkmap.nnz_ = idxCSCLcl ;
        isSrt_ = false;

        return blkId;
    }

    [[nodiscard]] size_t stack(CSCViewConst<T> smat, ConcatMode catmode, std::string_view name={}){
        assert(!this->isPerm_ && "Matrix has been pertmutated so block map is INVALID!");
        assert(smat.is_valid());

        size_t mRows = smat.rows;
        size_t nCols = smat.cols;
        size_t nnz = smat.nnz;
        
        // move self matrix and determine concated matrix position
        auto [rStrt, cStrt] = ConcatMove(catmode, mRows, nCols);

        //register a new mapping 
        size_t blkId = blkmap_.size();
        size_t offsetelemap = 0;
        for(size_t idxBlk=0; idxBlk<blkId; ++idxBlk){
            offsetelemap += blkmap_[idxBlk].nnz_;
        }
        blkmap_.emplace_back(rStrt, cStrt, mRows, nCols, offsetelemap, nnz, false,
                             resolveBlkName(blkId, name), !name.empty());
        auto& blkmap = blkmap_.back();

        triplets_.reserve(triplets_.size() + nnz);
        // LOOP
        size_t idxCSCLcl = 0;
        for(size_t idxC = 0; idxC < nCols; ++idxC){
            size_t colStart = smat.colPtr[idxC];
            size_t colEnd   = smat.colPtr[idxC + 1];
            for(size_t p = colStart; p < colEnd; ++p){
                size_t rLcl = smat.rowIdx[p];
                T val = smat.values[p];
                triplets_.emplace_back(rStrt + rLcl, cStrt + idxC, val, true, blkId, idxCSCLcl);
                blkmap.elemap_.emplace_back(typename BlkMap::EleMap{rLcl, idxC, SIZE_MAX});
                ++idxCSCLcl;
            }
        }
        isSrt_ = false;

        return blkId;
    }

    [[nodiscard]] std::vector<size_t> stack(const SpMatMtbl<T>& mat, ConcatMode catmode,
                    std::string_view name={}){
        assert(!this->isPerm_ && "Matrix has been pertmutated so block map is INVALID!");
        assert(!mat.isPerm_ && "Input matrix has been permuted so block map is INVALID!");

        // move self matrix and determine concated matrix position
        auto [rStrt, cStrt] = ConcatMove(catmode, mat.m_, mat.n_);
        // vector dilation
        this->triplets_.reserve(this->triplets_.size() + mat.getSizeTriplets());
        this->blkmap_.reserve(this->blkmap_.size() + mat.getSizeBlkmap());

        /* append block map */
        size_t offsetBlkId = this->blkmap_.size();      // append B.blkId at end of A
        size_t offsetelemap = 0;
        for(size_t idxBlk=0; idxBlk < offsetBlkId; ++idxBlk){
            offsetelemap += this->blkmap_[idxBlk].nnz_;
        }
        //blockid list
        std::vector<size_t> blkidlist;
        blkidlist.reserve(mat.getSizeBlkmap());
        const size_t numSubBlks = mat.blkmap_.size();
        for(size_t subIdx = 0; subIdx < numSubBlks; ++subIdx){
            const auto& blk = mat.blkmap_[subIdx];
            const size_t newBlkId = this->blkmap_.size();
            blkidlist.push_back(newBlkId);

            BlkMap blkCopy = blk;
            blkCopy.rStrt_ += rStrt;
            blkCopy.cStrt_ += cStrt;
            blkCopy.offsetelemap_ = offsetelemap;
            assignCopiedBlkName(blkCopy, newBlkId, subIdx, numSubBlks, name);
            for(auto& ele : blkCopy.elemap_){
                ele.idxCSC_ = SIZE_MAX;
            }
            offsetelemap += blkCopy.nnz_;
            this->blkmap_.emplace_back(std::move(blkCopy));
        }

        /* append triplets */
        for(const auto& trip: mat.triplets_){
            const size_t newBlkId = (trip.blkId == SIZE_MAX) ? SIZE_MAX : (trip.blkId + offsetBlkId);
            this->triplets_.emplace_back(trip.row + rStrt, trip.col + cStrt, trip.value, trip.isHld,
                    newBlkId, trip.idxCSCLcl);
        }
        
        isSrt_ = false;

        return blkidlist;
    }

    /*Function: sorted and compressed to CSC*/
    void setFromTriplets(T epsilon=1e-6){
        // 1. 按照 CSC 的主序进行排序：先按列排，列相同则按行排
        std::sort(triplets_.begin(), triplets_.end(),[](const Triplet& a, const Triplet& b){
            if(a.col!=b.col) return a.col<b.col;
            return a.row<b.row;
        });

        // reset vector
        values_.clear();
        rowIdx_.clear();
        colPtr_.assign(n_ + 1, 0);
        if (triplets_.empty()) {
            isSrt_ = true;
            return;
        }
        values_.reserve(triplets_.size());
        rowIdx_.reserve(triplets_.size());

        // 2. Traverse and generate CSC by Columns > Row
        size_t curCol = 0;
        for(const auto& elem : triplets_){
            if(elem.row>=m_ || elem.col>=n_) throw std::out_of_range("Element' index out of matrix bounds");

            // world CSC index
            size_t idxCSC = SIZE_MAX;
            
            // check whether into new column, or update colPtr_: middle columns might be empty
            while(curCol < elem.col){
                ++curCol;
                colPtr_[curCol] = values_.size();
                // If Col0 has values, colPtr_[0]==0; If not, colPtr_[0]==colPtr_[1]=0 either.
                // If Colj is empty, colPtr_[j]==colPtr_[j+1]
            }
            // add new element or accumulation same element
            // avoid 前一列的最后一个元素与新列的第一个元素恰好行号相同
            if(!values_.empty() && ( values_.size()>colPtr_[curCol]&&(rowIdx_.back()==elem.row)) && curCol==elem.col){
                values_.back() += elem.value;
                idxCSC = values_.size()-1;
            }else{
                if(elem.isHld==true || std::abs(elem.value)>epsilon ){ 
                    rowIdx_.push_back(elem.row);
                    values_.push_back(elem.value);
                    idxCSC = values_.size()-1;
                }else{
                    idxCSC = SIZE_MAX ;
                }
            }

            // write world CSC index in full matrix
            if(elem.blkId!=SIZE_MAX && idxCSC != SIZE_MAX){
                blkmap_[elem.blkId].elemap_[elem.idxCSCLcl].idxCSC_ = idxCSC;
            }

        }

        // 3. fill in tail of colPtr_
        while(curCol < n_){
           ++curCol;
           colPtr_[curCol] = values_.size();
        }
        isSrt_ = true;
    }

    /* Function: invoke operation on triplets_*/
    /* Only accept named function/lamda Fn& */
    template<typename Fn>
    requires std::invocable<Fn&, Triplet&>
    void transformTriplets(Fn& fn, bool rebuildCSC = true, T epsilon=1e-6){
        for(auto& triplet : triplets_){
            std::invoke(fn, triplet);
        }
        isSrt_ = false;
        if(rebuildCSC) setFromTriplets(epsilon);
    }

    /* Extract a contiguous row slice [rStart, rStart + rCount) as an independent single-block SpMatMtbl */
    [[nodiscard]] SpMatMtbl<T> sliceRows(size_t rStart, size_t rCount, std::string_view name = {}) const {
        assert(!this->isPerm_ && "Matrix has been pertmutated so sliceRows is INVALID!");
        assert(this->isSrt_ && "Call setFromTriplets() before sliceRows()!");
        if (rStart + rCount > m_) {
            throw std::out_of_range("sliceRows range exceeds matrix row bounds");
        }

        std::vector<T> vals;
        std::vector<size_t> rowIdx;
        std::vector<size_t> colPtr(n_ + 1, 0);
        const size_t rEnd = rStart + rCount;

        for (size_t c = 0; c < n_; ++c) {
            colPtr[c] = vals.size();
            for (size_t p = colPtr_[c]; p < colPtr_[c + 1]; ++p) {
                const size_t r = rowIdx_[p];
                if (r >= rStart && r < rEnd) {
                    vals.push_back(values_[p]);
                    rowIdx.push_back(r - rStart);
                }
            }
        }
        colPtr[n_] = vals.size();

        SpMatMtbl<T> sub(rCount, n_);
        static const T dummyVal = T(0);
        static const size_t dummyIdx = 0;
        const T* valPtr = vals.empty() ? &dummyVal : vals.data();
        const size_t* rowPtr = rowIdx.empty() ? &dummyIdx : rowIdx.data();

        [[maybe_unused]] const size_t blkId = sub.addBlkMtrx(
            0, 0,
            CSCViewConst<T>{rCount, n_, vals.size(), valPtr, rowPtr, colPtr.data()},
            name);
        sub.setFromTriplets();
        return sub;
    }

private:
    static std::string resolveBlkName(size_t blkId, std::string_view name) {
        return name.empty() ? ("B_" + std::to_string(blkId)) : std::string(name);
    }

    static void assignCopiedBlkName(BlkMap& blkCopy, size_t newBlkId, size_t subIdx,
                                    size_t numSubBlks, std::string_view name) {
        if (!name.empty()) {
            if (numSubBlks == 1) {
                blkCopy.name_ = std::string(name);
            } else {
                blkCopy.name_ = std::string(name) + "_" +
                                (blkCopy.hasCustomName_ ? blkCopy.name_ : std::to_string(subIdx));
            }
            blkCopy.hasCustomName_ = true;
        } else if (!blkCopy.hasCustomName_) {
            blkCopy.name_ = "B_" + std::to_string(newBlkId);
        }
    }

    mutable std::vector<Triplet> triplets_;
    mutable std::vector<BlkMap> blkmap_;
    mutable bool isSrt_ = false;    // whether triplets_ and CSC is sorted
    mutable bool isPerm_ = false;   // whether matrix's values_ is permutated against original blkid_ and elemap_;

    std::vector<T> values_;
    std::vector<size_t> colPtr_;
    std::vector<size_t> rowIdx_;

    /*Internal auxiliary function*/
    std::pair<size_t, size_t> 
    ConcatMove(ConcatMode catmode, size_t mRows, size_t nCols){
        size_t rStrt = 0, cStrt = 0;    // Start of input block matrix
        size_t old_m = this->m_;
        size_t old_n = this->n_;

        switch (catmode) {
            case ConcatMode::Rght :
                rStrt = 0;
                cStrt = old_n;
                this->n_ += nCols;
                this->m_ = std::max(old_m, mRows);
                break;
            case ConcatMode::Bttm :
                rStrt = old_m;
                cStrt = 0;
                this->m_ += mRows;
                this->n_ = std::max(old_n, nCols);
                break;
            case ConcatMode::BttmRght :
                rStrt = old_m;
                cStrt = old_n;
                this->m_ += mRows;
                this->n_ += nCols;
                break;
            case ConcatMode::TopRght :      // Special case, first move self down
                shift(mRows, DrctShift::Down);
                rStrt = 0;
                cStrt = old_n;
                this->m_ += mRows;
                this->n_ += nCols;
                break;
            case ConcatMode::BttmLft :      // Special case, first move self right
                shift(nCols, DrctShift::Rght);
                rStrt = old_m;
                cStrt = 0;
                this->m_ += mRows;
                this->n_ += nCols;
                break;
        }

        return std::make_pair(rStrt, cStrt);
    }
    void shift(size_t N, DrctShift drct){
        assert(!this->isPerm_ && "Matrix has been pertmutated so block map is INVALID!");
        if(N==0) return;
        switch (drct) {
            case DrctShift::Rght :
                // move block matrix
                for(auto& blk: blkmap_) blk.cStrt_ += N;
                // move triplet
                for(auto& trip: triplets_) trip.col += N;
                break;
            case DrctShift::Down :
                // move block matrix
                for(auto& blk: blkmap_) blk.rStrt_ += N;
                // move triplet
                for(auto& trip: triplets_) trip.row += N;
                break;
        }
    }
};

// Kronecker Product
// template<T>
// SpMatMtbl<T>& kron(){

// }

// Diagonal assembly

/* Create special matrix types using SpMatMtbl or SpMatSttc*/

/* Identity matrix*/
template<typename T>
SpMatMtbl<T> IdentMatMtbl(size_t dims, T eleval = T(1.0), std::string_view name = {}){
    SpMatMtbl<T> idmat(dims, dims); 

    std::vector<T> diagVal(dims, eleval);
    std::vector<size_t> diagRowIdx(dims);
    std::vector<size_t> diagColIdx(dims + 1);

    for(size_t idx = 0; idx < dims; ++idx){
        diagRowIdx[idx] = idx;
        diagColIdx[idx] = idx;
    }
    diagColIdx[dims] = dims;

    [[maybe_unused]] const size_t blkId = idmat.addBlkMtrx(0, 0,
        CSCViewConst<T>{dims, dims, dims, diagVal.data(), diagRowIdx.data(), diagColIdx.data()},
        name);
    idmat.setFromTriplets();

    return idmat;
}

/**
 * @brief Convert a dense Eigen matrix into a compressed AlgeFlow::SpMatMtbl<T>.
 */
template<typename T>
SpMatMtbl<T> Eigen2SpMatMtbl(const Eigen::MatrixXd& dense,
                              T reference = 1.0, T epsilon = 1e-6,
                              std::string_view name = {}) {
    Eigen::SparseMatrix<T, Eigen::ColMajor, Eigen::Index> sp =
        dense.sparseView(reference, epsilon);
    sp.makeCompressed();

    const size_t rows = static_cast<size_t>(sp.rows());
    const size_t cols = static_cast<size_t>(sp.cols());
    const size_t nnz = static_cast<size_t>(sp.nonZeros());

    std::vector<size_t> rowIdx(nnz);
    for (size_t i = 0; i < nnz; ++i) {
        rowIdx[i] = static_cast<size_t>(sp.innerIndexPtr()[i]);
    }

    std::vector<size_t> colPtr(cols + 1);
    for (size_t j = 0; j <= cols; ++j) {
        colPtr[j] = static_cast<size_t>(sp.outerIndexPtr()[j]);
    }

    SpMatMtbl<T> mtbl(rows, cols);
    [[maybe_unused]] const size_t blkId = mtbl.addBlkMtrx(0, 0, CSCViewConst<T>{
        rows,
        cols,
        nnz,
        sp.valuePtr(),
        rowIdx.data(),
        colPtr.data()
    }, name);
    mtbl.setFromTriplets();
    return mtbl;
}


} // namespace AlgeFlow

#endif // ALGEFLOW_SPARSE_MATRIX_HPP
