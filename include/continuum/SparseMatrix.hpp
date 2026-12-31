#pragma once

#include "continuum/Vector.hpp"

#include <cstddef>
#include <vector>

namespace continuum {

// Compressed Sparse Row (CSR) matrix. The sparsity pattern is fixed
// after assembly from triplets; repeated entries are summed.
class SparseMatrix {
public:
    struct Triplet {
        std::size_t row;
        std::size_t col;
        double value;
    };

    SparseMatrix(std::size_t rows, std::size_t cols,
                 std::vector<Triplet> entries = {});

    SparseMatrix(const SparseMatrix&) = default;
    SparseMatrix(SparseMatrix&& other);
    SparseMatrix& operator=(SparseMatrix other) noexcept;

    [[nodiscard]] std::size_t rows() const noexcept;
    [[nodiscard]] std::size_t cols() const noexcept;
    [[nodiscard]] std::size_t nonZeros() const noexcept;

    // Read-only CSR storage; entries are sorted by column within each row.
    [[nodiscard]] const std::vector<std::size_t>& rowOffsets() const noexcept;
    [[nodiscard]] const std::vector<std::size_t>& columnIndices() const noexcept;
    [[nodiscard]] const std::vector<double>& values() const noexcept;

    [[nodiscard]] double operator()(std::size_t row, std::size_t col) const;
    [[nodiscard]] Vector operator*(const Vector& vector) const;
    [[nodiscard]] Vector diagonal() const;
    [[nodiscard]] SparseMatrix transpose() const;

private:
    std::size_t rows_;
    std::size_t cols_;
    std::vector<std::size_t> row_offsets_;
    std::vector<std::size_t> column_indices_;
    std::vector<double> values_;

    void swap(SparseMatrix& other) noexcept;
};

} // namespace continuum
