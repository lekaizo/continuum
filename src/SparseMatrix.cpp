#include "continuum/SparseMatrix.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace continuum {
namespace {

std::size_t offsetCount(std::size_t rows) {
    if (rows == std::numeric_limits<std::size_t>::max()) {
        throw std::length_error("Sparse matrix row count is too large.");
    }
    return rows + 1;
}

} // namespace

SparseMatrix::SparseMatrix(std::size_t rows, std::size_t cols,
                           std::vector<Triplet> entries)
    : rows_(rows), cols_(cols), row_offsets_(offsetCount(rows), 0) {
    for (const auto& entry : entries) {
        if (entry.row >= rows_ || entry.col >= cols_) {
            throw std::out_of_range("Sparse matrix triplet index out of range.");
        }
    }

    // Preserve input order for duplicate coordinates.
    std::stable_sort(entries.begin(), entries.end(),
        [](const Triplet& a, const Triplet& b) {
            return a.row < b.row || (a.row == b.row && a.col < b.col);
        });

    // Merge duplicate coordinates and omit exact zeros.
    for (std::size_t i = 0; i < entries.size();) {
        const std::size_t row = entries[i].row;
        const std::size_t col = entries[i].col;
        double value = entries[i++].value;

        while (i < entries.size() &&
               entries[i].row == row && entries[i].col == col) {
            value += entries[i++].value;
        }

        if (value != 0.0) {
            column_indices_.push_back(col);
            values_.push_back(value);
            ++row_offsets_[row + 1];
        }
    }

    // Convert row counts into offsets, including empty rows.
    for (std::size_t i = 0; i < rows_; ++i) {
        row_offsets_[i + 1] += row_offsets_[i];
    }
}

SparseMatrix::SparseMatrix(SparseMatrix&& other)
    : SparseMatrix(0, 0) {
    swap(other);
}

SparseMatrix& SparseMatrix::operator=(SparseMatrix other) noexcept {
    swap(other);
    return *this;
}

void SparseMatrix::swap(SparseMatrix& other) noexcept {
    std::swap(rows_, other.rows_);
    std::swap(cols_, other.cols_);
    row_offsets_.swap(other.row_offsets_);
    column_indices_.swap(other.column_indices_);
    values_.swap(other.values_);
}

std::size_t SparseMatrix::rows() const noexcept {
    return rows_;
}

std::size_t SparseMatrix::cols() const noexcept {
    return cols_;
}

std::size_t SparseMatrix::nonZeros() const noexcept {
    return values_.size();
}

const std::vector<std::size_t>& SparseMatrix::rowOffsets() const noexcept {
    return row_offsets_;
}

const std::vector<std::size_t>& SparseMatrix::columnIndices() const noexcept {
    return column_indices_;
}

const std::vector<double>& SparseMatrix::values() const noexcept {
    return values_;
}

double SparseMatrix::operator()(std::size_t row, std::size_t col) const {
    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range("Sparse matrix index out of range.");
    }

    using Difference = std::vector<std::size_t>::difference_type;
    const auto begin = column_indices_.begin()
                     + static_cast<Difference>(row_offsets_[row]);
    const auto end = column_indices_.begin()
                   + static_cast<Difference>(row_offsets_[row + 1]);
    const auto it = std::lower_bound(begin, end, col);
    if (it == end || *it != col) {
        return 0.0;
    }
    return values_[static_cast<std::size_t>(it - column_indices_.begin())];
}

Vector SparseMatrix::operator*(const Vector& vector) const {
    if (cols_ != vector.size()) {
        throw std::invalid_argument("Incompatible sparse matrix-vector dimensions.");
    }

    Vector result(rows_);
    for (std::size_t i = 0; i < rows_; ++i) {
        double sum = 0.0;
        for (std::size_t k = row_offsets_[i]; k < row_offsets_[i + 1]; ++k) {
            sum += values_[k] * vector[column_indices_[k]];
        }
        result[i] = sum;
    }
    return result;
}

Vector SparseMatrix::diagonal() const {
    const std::size_t n = std::min(rows_, cols_);
    Vector result(n);
    for (std::size_t i = 0; i < n; ++i) {
        result[i] = (*this)(i, i);
    }
    return result;
}

SparseMatrix SparseMatrix::transpose() const {
    SparseMatrix result(cols_, rows_);
    result.column_indices_.resize(nonZeros());
    result.values_.resize(nonZeros());

    for (std::size_t col : column_indices_) {
        ++result.row_offsets_[col + 1];
    }
    for (std::size_t i = 0; i < result.rows_; ++i) {
        result.row_offsets_[i + 1] += result.row_offsets_[i];
    }

    // Each original column becomes a row; traversing original rows
    // in order keeps the transposed column indices sorted.
    auto next = result.row_offsets_;
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t k = row_offsets_[i]; k < row_offsets_[i + 1]; ++k) {
            const std::size_t pos = next[column_indices_[k]]++;
            result.column_indices_[pos] = i;
            result.values_[pos] = values_[k];
        }
    }
    return result;
}

} // namespace continuum
