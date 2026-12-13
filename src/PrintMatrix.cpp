#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cassert>

#include "Eigen/Core"
#include "Eigen/Dense"
#include "Eigen/Sparse"

#include "PrintMatrix.hpp"

namespace AlgeFlow {

namespace {
struct StreamFormatGuard {
    std::ostream& os;
    std::ios_base::fmtflags flags;
    std::streamsize prec;

    explicit StreamFormatGuard(std::ostream& s)
        : os(s), flags(s.flags()), prec(s.precision()) {}
    ~StreamFormatGuard() {
        os.flags(flags);
        os.precision(prec);
    }
};

std::string formatBlkLabel(const SpMatMtbl<double>::BlkMap& blk, size_t blkId) {
    const std::string base = blk.name_.empty() ? ("B_" + std::to_string(blkId)) : blk.name_;
    return blk.isTrsp_ ? (base + "^T") : base;
}
} // namespace

// 1. Aligned printing of colPtr, rowIdx, and values
void print_csc_aligned(const SpMatMtbl<double>& mat, std::ostream& os) {
    StreamFormatGuard guard(os);
    os << "\n======================================================================\n";
    os << "  CSC Column Pointer & Element Alignment Table\n";
    os << "======================================================================\n";

    const auto& colPtr = mat.colPtr();
    const auto& rowIdx = mat.rowIdx();
    const auto& values = mat.values();

    // 1. Print colPtr array aligned with column indices
    os << "\ncolPtr Array:\n";
    os << "  Col Index :";
    for (size_t j = 0; j < colPtr.size(); ++j) {
        os << std::setw(6) << j;
    }
    os << "\n  colPtr    :";
    for (size_t j = 0; j < colPtr.size(); ++j) {
        os << std::setw(6) << colPtr[j];
    }
    os << "\n\n";

    // 2. Aligned column-by-column breakdown of rowIdx & values
    os << " " << std::setw(6) << "Col"
       << " | " << std::setw(14) << "colPtr Range"
       << " | " << std::setw(10) << "CSC Index"
       << " | " << std::setw(10) << "Row Index"
       << " | " << std::setw(14) << "Value" << "\n";
    os << "----------------------------------------------------------------------\n";

    for (size_t j = 0; j < mat.cols(); ++j) {
        size_t start = colPtr[j];
        size_t end = colPtr[j + 1];

        std::string rangeStr = "[" + std::to_string(start) + ", " + std::to_string(end) + ")";

        if (start == end) {
            os << " " << std::setw(6) << j
               << " | " << std::setw(14) << rangeStr
               << " | " << std::setw(10) << "(empty)"
               << " | " << std::setw(10) << "-"
               << " | " << std::setw(14) << "-" << "\n";
        } else {
            for (size_t p = start; p < end; ++p) {
                os << " " << std::setw(6) << (p == start ? std::to_string(j) : "")
                   << " | " << std::setw(14) << (p == start ? rangeStr : "")
                   << " | " << std::setw(10) << p
                   << " | " << std::setw(10) << rowIdx[p]
                   << " | " << std::setw(14) << std::fixed << std::setprecision(4) << values[p]
                   << "\n";
            }
        }
    }
}

// 2. Print block matrix info and mapping relationship in blkmap_
void print_spmatmtbl_info(const SpMatMtbl<double>& mat, std::ostream& os) {
    StreamFormatGuard guard(os);
    const auto& blkmapList = mat.blkmap();

    os << "Dimensions        : " << mat.rows() << " x " << mat.cols() << "\n";
    os << "Non-zeros         : " << mat.nonZeros() << "\n";
    os << "Non-zeros percent : " << (mat.rows() * mat.cols() > 0
                                      ? static_cast<double>(mat.nonZeros()) / (mat.rows() * mat.cols())
                                      : 0.0) << "\n";
    os << "Permuted          : " << (mat.isPerm() ? "yes" : "no") << "\n";

    if (mat.isPerm()) {
        os << "\n[Note] Matrix is symmetrically permuted (isPerm_ == true); block structure layout omitted.\n";
        return;
    }

    os << "Total Sub-blocks  : " << mat.getSizeBlkmap() << "\n";

    os << "\n=========================================================================================\n";
    os << "  Block Map Info & Simplified Block Matrix View (blkmap_)\n";
    os << "=========================================================================================\n";

    // 1. High-Level Simplified Block Matrix Summary Table
    int nameW = 12;
    for (size_t blkId = 0; blkId < blkmapList.size(); ++blkId) {
        nameW = std::max(nameW, static_cast<int>(formatBlkLabel(blkmapList[blkId], blkId).size()) + 2);
    }

    const int summaryDashW = 6 + nameW + 18 + 20 + 15 + 12 + 16;
    os << "\n--- Simplified Block Matrix Summary ---\n";
    os << " " << std::setw(4) << "ID"
       << " | " << std::setw(nameW) << "Block Name"
       << " | " << std::setw(18) << "Origin (Row, Col)"
       << " | " << std::setw(20) << "Placed Size (R x C)"
       << " | " << std::setw(15) << "Non-Zeros (NNZ)"
       << " | " << std::setw(12) << "Transposed" << "\n";
    os << std::string(static_cast<size_t>(summaryDashW), '-') << "\n";

    for (size_t blkId = 0; blkId < blkmapList.size(); ++blkId) {
        const auto& blk = blkmapList[blkId];
        const std::string blkLbl = formatBlkLabel(blk, blkId);
        std::string posStr = "(" + std::to_string(blk.rStrt_) + ", " + std::to_string(blk.cStrt_) + ")";
        std::string sizeStr = std::to_string(blk.rows_) + " x " + std::to_string(blk.cols_);
        std::string trspStr = blk.isTrsp_
            ? ("yes(" + std::to_string(blk.cols_) + "x" + std::to_string(blk.rows_) + ")")
            : "no";

        os << " " << std::setw(4) << blkId
           << " | " << std::setw(nameW) << blkLbl
           << " | " << std::setw(18) << posStr
           << " | " << std::setw(20) << sizeStr
           << " | " << std::setw(15) << blk.nnz_
           << " | " << std::setw(12) << trspStr << "\n";
    }

    if (blkmapList.empty() || mat.rows() == 0 || mat.cols() == 0) {
        return;
    }

    // 2. Partition [0, mat.rows()) and [0, mat.cols()) by all block start/end boundaries
    //    so each block occupies all row/column bands corresponding to its actual extent.
    std::vector<size_t> rowCuts = {0, mat.rows()};
    std::vector<size_t> colCuts = {0, mat.cols()};
    for (const auto& blk : blkmapList) {
        rowCuts.push_back(std::min(blk.rStrt_, mat.rows()));
        rowCuts.push_back(std::min(blk.rStrt_ + blk.rows_, mat.rows()));
        colCuts.push_back(std::min(blk.cStrt_, mat.cols()));
        colCuts.push_back(std::min(blk.cStrt_ + blk.cols_, mat.cols()));
    }
    std::sort(rowCuts.begin(), rowCuts.end());
    rowCuts.erase(std::unique(rowCuts.begin(), rowCuts.end()), rowCuts.end());
    std::sort(colCuts.begin(), colCuts.end());
    colCuts.erase(std::unique(colCuts.begin(), colCuts.end()), colCuts.end());

    if (rowCuts.size() < 2 || colCuts.size() < 2) {
        return;
    }

    const size_t nBandRows = rowCuts.size() - 1;
    const size_t nBandCols = colCuts.size() - 1;
    std::vector<std::vector<std::string>> blockGrid(
        nBandRows, std::vector<std::string>(nBandCols, "."));

    for (size_t blkId = 0; blkId < blkmapList.size(); ++blkId) {
        const auto& blk = blkmapList[blkId];
        if (blk.rows_ == 0 || blk.cols_ == 0) {
            continue;
        }
        const size_t rBeg = std::min(blk.rStrt_, mat.rows());
        const size_t rEnd = std::min(blk.rStrt_ + blk.rows_, mat.rows());
        const size_t cBeg = std::min(blk.cStrt_, mat.cols());
        const size_t cEnd = std::min(blk.cStrt_ + blk.cols_, mat.cols());

        const size_t riBeg = static_cast<size_t>(
            std::lower_bound(rowCuts.begin(), rowCuts.end(), rBeg) - rowCuts.begin());
        const size_t riEnd = static_cast<size_t>(
            std::lower_bound(rowCuts.begin(), rowCuts.end(), rEnd) - rowCuts.begin());
        const size_t ciBeg = static_cast<size_t>(
            std::lower_bound(colCuts.begin(), colCuts.end(), cBeg) - colCuts.begin());
        const size_t ciEnd = static_cast<size_t>(
            std::lower_bound(colCuts.begin(), colCuts.end(), cEnd) - colCuts.begin());

        const std::string tag = formatBlkLabel(blk, blkId);
        for (size_t ri = riBeg; ri < riEnd; ++ri) {
            for (size_t ci = ciBeg; ci < ciEnd; ++ci) {
                blockGrid[ri][ci] = (blockGrid[ri][ci] == ".") ? tag : (blockGrid[ri][ci] + "+" + tag);
            }
        }
    }

    auto bandLabel = [](char axis, size_t beg, size_t endExcl) {
        if (beg + 1 == endExcl) {
            return std::string(1, axis) + "[" + std::to_string(beg) + "]";
        }
        return std::string(1, axis) + "[" + std::to_string(beg) + "~" + std::to_string(endExcl - 1) + "]";
    };

    int cellW = 12;
    int rowLblW = 12;
    for (size_t ci = 0; ci < nBandCols; ++ci) {
        cellW = std::max(cellW, static_cast<int>(bandLabel('c', colCuts[ci], colCuts[ci + 1]).size()) + 2);
    }
    for (size_t ri = 0; ri < nBandRows; ++ri) {
        rowLblW = std::max(rowLblW, static_cast<int>(bandLabel('r', rowCuts[ri], rowCuts[ri + 1]).size()) + 2);
        for (size_t ci = 0; ci < nBandCols; ++ci) {
            cellW = std::max(cellW, static_cast<int>(blockGrid[ri][ci].size()) + 2);
        }
    }

    os << "\n--- Simplified 2D Block Matrix Layout View ---\n";

    os << std::string(static_cast<size_t>(rowLblW), ' ') << " |";
    for (size_t ci = 0; ci < nBandCols; ++ci) {
        os << std::setw(cellW) << bandLabel('c', colCuts[ci], colCuts[ci + 1]);
    }
    os << "\n" << std::string(static_cast<size_t>(rowLblW), '-') << "-+";
    for (size_t ci = 0; ci < nBandCols; ++ci) {
        os << std::string(static_cast<size_t>(cellW), '-');
    }
    os << "\n";

    for (size_t ri = 0; ri < nBandRows; ++ri) {
        os << std::setw(rowLblW) << bandLabel('r', rowCuts[ri], rowCuts[ri + 1]) << " |";
        for (size_t ci = 0; ci < nBandCols; ++ci) {
            os << std::setw(cellW) << blockGrid[ri][ci];
        }
        os << "\n";
    }
}

void print_blkmap_mapping(const SpMatMtbl<double>& mat, std::ostream& os) {
    StreamFormatGuard guard(os);

    if (mat.isPerm()) {
        os << "\n[Note] Matrix is symmetrically permuted (isPerm_ == true); block element mapping omitted.\n";
        return;
    }

    const auto& blkmapList = mat.blkmap();
    const auto& values = mat.values();

    os << "\n--- Detailed Local-to-Global Element Mappings ---\n";
    for (size_t blkId = 0; blkId < blkmapList.size(); ++blkId) {
        const auto& blk = blkmapList[blkId];
        os << "\n[Block #" << blkId << ": " << formatBlkLabel(blk, blkId) << "]"
           << " Origin: (" << blk.rStrt_ << ", " << blk.cStrt_ << ")"
           << " | Placed Size: " << blk.rows_ << " x " << blk.cols_;
        if (blk.isTrsp_) {
            os << " (Transposed from " << blk.cols_ << " x " << blk.rows_ << ")";
        }
        os << " | nnz: " << blk.nnz_
           << " | isTrsp: " << (blk.isTrsp_ ? "true" : "false") << "\n";

        os << "  " << std::setw(14) << (blk.isTrsp_ ? "TrspLocal(r,c)" : "Local (r, c)")
           << " -> " << std::setw(14) << "World (r, c)"
           << " -> " << std::setw(12) << "CSC Index"
           << " -> " << std::setw(14) << "Value" << "\n";
        os << "  -------------------------------------------------------------------\n";

        struct DispEntry {
            size_t rAct;
            size_t cAct;
            size_t idxCSC;
        };
        std::vector<DispEntry> entries;
        entries.reserve(blk.elemap_.size());
        for (const auto& ele : blk.elemap_) {
            const size_t rAct = blk.isTrsp_ ? ele.idxCLcl_ : ele.idxRLcl_;
            const size_t cAct = blk.isTrsp_ ? ele.idxRLcl_ : ele.idxCLcl_;
            entries.push_back(DispEntry{rAct, cAct, ele.idxCSC_});
        }
        if (blk.isTrsp_) {
            std::sort(entries.begin(), entries.end(), [](const DispEntry& a, const DispEntry& b) {
                if (a.cAct != b.cAct) return a.cAct < b.cAct;
                return a.rAct < b.rAct;
            });
        }

        for (const auto& ent : entries) {
            const size_t wRow = blk.rStrt_ + ent.rAct;
            const size_t wCol = blk.cStrt_ + ent.cAct;

            std::string lPos = "(" + std::to_string(ent.rAct) + ", " + std::to_string(ent.cAct) + ")";
            std::string wPos = "(" + std::to_string(wRow) + ", " + std::to_string(wCol) + ")";

            os << "  " << std::setw(14) << lPos
               << " -> " << std::setw(14) << wPos;

            if (ent.idxCSC < SIZE_MAX) {
                os << " -> csc [" << std::setw(4) << ent.idxCSC << "]"
                   << " -> " << std::setw(14) << std::fixed << std::setprecision(4) << values[ent.idxCSC];
            } else {
                os << " -> csc [ SIZE_MAX ] (filtered/unmapped)";
            }
            os << "\n";
        }
    }
}

void print_dense_view(const SpMatMtbl<double>& mat, std::ostream& os) {
    StreamFormatGuard guard(os);
    os << "\n======================================================================\n";
    os << "  Full Matrix Grid View\n";
    os << "======================================================================\n";
    Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(mat.rows(), mat.cols());

    const auto& vals = mat.values();
    const auto& colPtr = mat.colPtr();
    const auto& rowIdx = mat.rowIdx();

    for (size_t j = 0; j < mat.cols(); ++j) {
        for (size_t p = colPtr[j]; p < colPtr[j + 1]; ++p) {
            dense(rowIdx[p], j) = vals[p];
        }
    }

    for (size_t i = 0; i < mat.rows(); ++i) {
        for (size_t j = 0; j < mat.cols(); ++j) {
            if (std::abs(dense(i, j)) < 1e-12) {
                os << std::setw(6) << ".";
            } else {
                os << std::setw(6) << std::setprecision(2) << std::fixed << dense(i, j);
            }
        }
        os << "\n";
    }
}

}