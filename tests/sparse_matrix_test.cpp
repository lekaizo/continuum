#include "continuum/Matrix.hpp"
#include "continuum/SparseMatrix.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

using continuum::Matrix;
using continuum::SparseMatrix;
using continuum::Vector;

void require(bool condition) {
    if (!condition) {
        throw std::runtime_error("Sparse matrix test failed.");
    }
}

template <typename Exception, typename Function>
void requireThrows(Function function) {
    bool rejected = false;
    try {
        function();
    } catch (const Exception&) {
        rejected = true;
    }
    require(rejected);
}

void requireVectorEqual(const Vector& a, const Vector& b) {
    require(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        require(std::abs(a[i] - b[i]) < 1e-12);
    }
}

int main() {
    // Unsorted triplets, duplicates, exact zeros, and an empty row.
    const SparseMatrix A(4, 5, {
        {2, 3, 7}, {0, 4, 2}, {0, 1, 5}, {2, 3, -2},
        {0, 1, -1}, {3, 0, 6}, {3, 2, 3}, {3, 2, -3},
        {2, 1, 0}
    });

    require(A.rows() == 4 && A.cols() == 5 && A.nonZeros() == 4);
    require(A.rowOffsets() == std::vector<std::size_t>{0, 2, 2, 3, 4});
    require(A.columnIndices() == std::vector<std::size_t>{1, 4, 3, 0});
    require(A.values() == std::vector<double>{4, 2, 5, 6});
    require(A(0, 1) == 4 && A(2, 3) == 5 && A(3, 0) == 6);
    require(A(1, 2) == 0 && A(3, 2) == 0 && A(0, 0) == 0);

    const Matrix dense{{0, 4, 0, 0, 2}, {0, 0, 0, 0, 0},
                       {0, 0, 0, 5, 0}, {6, 0, 0, 0, 0}};
    const Vector x{1, 2, 3, 4, 5};
    requireVectorEqual(A * x, Vector{18, 0, 20, 6});
    requireVectorEqual(A * x, dense * x);

    const SparseMatrix At = A.transpose();
    require(At.rows() == 5 && At.cols() == 4 && At.nonZeros() == 4);
    require(At.rowOffsets() == std::vector<std::size_t>{0, 1, 2, 2, 3, 4});
    require(At.columnIndices() == std::vector<std::size_t>{3, 0, 2, 0});
    require(At.values() == std::vector<double>{6, 4, 5, 2});
    const SparseMatrix Att = At.transpose();
    require(Att.rowOffsets() == A.rowOffsets());
    require(Att.columnIndices() == A.columnIndices());
    require(Att.values() == A.values());

    const SparseMatrix P(3, 3, {
        {0, 0, 2}, {0, 1, -1}, {1, 0, -1}, {1, 1, 2},
        {1, 2, -1}, {2, 1, -1}, {2, 2, 2}
    });
    requireVectorEqual(P * Vector{1, 2, 3}, Vector{0, 0, 4});
    requireVectorEqual(P.diagonal(), Vector{2, 2, 2});
    requireVectorEqual(A.diagonal(), Vector{0, 0, 0, 0});

    const SparseMatrix zero(3, 4);
    require(zero.nonZeros() == 0 && zero.rowOffsets().size() == 4);
    requireVectorEqual(zero * Vector(4), Vector(3));
    const SparseMatrix empty(0, 4);
    require(empty.rowOffsets() == std::vector<std::size_t>{0});
    require(empty.transpose().rows() == 4 && empty.transpose().cols() == 0);
    requireVectorEqual(SparseMatrix(3, 0) * Vector(0), Vector(3));

    SparseMatrix copy = A;
    require(copy.values() == A.values());
    SparseMatrix moved = std::move(copy);
    require(moved.values() == A.values());
    require(copy.rows() == 0 && copy.cols() == 0);
    require(copy.rowOffsets() == std::vector<std::size_t>{0});
    copy = P;
    require(copy.values() == P.values());

    requireThrows<std::out_of_range>([] { (void)SparseMatrix(2, 3, {{2, 0, 1}}); });
    requireThrows<std::out_of_range>([] { (void)SparseMatrix(2, 3, {{0, 3, 1}}); });
    requireThrows<std::out_of_range>([&] { (void)A(4, 0); });
    requireThrows<std::out_of_range>([&] { (void)A(0, 5); });
    requireThrows<std::invalid_argument>([&] { (void)(A * Vector(3)); });
    requireThrows<std::length_error>([] {
        (void)SparseMatrix(std::numeric_limits<std::size_t>::max(), 1);
    });
}
