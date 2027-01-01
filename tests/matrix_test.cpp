#include "continuum/Matrix.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

using continuum::Matrix;
using continuum::Vector;

void require(bool condition) {
    if (!condition) {
        throw std::runtime_error("Matrix test failed.");
    }
}

void requireEqual(const Matrix& actual, const Matrix& expected) {
    require(actual.rows() == expected.rows());
    require(actual.cols() == expected.cols());
    for (std::size_t i = 0; i < actual.rows(); ++i) {
        for (std::size_t j = 0; j < actual.cols(); ++j) {
            require(std::abs(actual(i, j) - expected(i, j)) < 1e-12);
        }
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

int main() {
    const Matrix A{{1, 2, 3}, {4, 5, 6}};
    const Matrix B{{7, 8}, {9, 10}, {11, 12}};
    const Matrix C{{6, 5, 4}, {3, 2, 1}};

    require(A.rows() == 2 && A.cols() == 3);
    require(A(1, 2) == 6.0);
    requireEqual(A + C, Matrix(2, 3, 7.0));
    requireEqual(A - C, Matrix{{-5, -3, -1}, {1, 3, 5}});
    requireEqual(A * 2.0, Matrix{{2, 4, 6}, {8, 10, 12}});
    requireEqual(2.0 * A, A * 2.0);
    requireEqual(A * B, Matrix{{58, 64}, {139, 154}});

    const Vector x{1, 2, 3};
    const Vector y = A * x;
    require(y.size() == 2 && y[0] == 14.0 && y[1] == 32.0);

    requireEqual(A.transpose(), Matrix{{1, 4}, {2, 5}, {3, 6}});
    requireEqual(A.transpose().transpose(), A);
    requireEqual(A * Matrix::identity(3), A);
    requireEqual(Matrix::identity(2) * A, A);
    require(Matrix{{1, 2}, {3, 4}}.trace() == 5.0);
    require(std::abs(Matrix{{3, 4}}.norm() - 5.0) < 1e-12);

    const Matrix pivot{{0, 2}, {3, 4}};
    require(pivot.determinant() == -6.0);
    requireEqual(pivot * pivot.inverse(), Matrix::identity(2));
    requireEqual(Matrix{{4, 7}, {2, 6}}.inverse(), Matrix{{0.6, -0.7}, {-0.2, 0.4}});
    const Matrix singular{{1, 2}, {2, 4}};
    require(singular.determinant() == 0.0 && singular.rank() == 1);
    requireThrows<std::runtime_error>([&] { (void)singular.inverse(); });
    require(A.rank() == 2 && A.transpose().rank() == 2);
    require(Matrix{{0, 0, 1}, {0, 0, 2}}.rank() == 1);
    require(Matrix(2, 3).rank() == 0);
    require(Matrix{{1e-100, 0}, {0, 2e-100}}.rank() == 2);
    require(std::abs(Matrix{{1e200, 0, 0}, {0, 1e200, 0}, {0, 0, 1e-200}}.determinant() / 1e200 - 1.0) < 1e-12);
    require(Matrix(0, 0).determinant() == 1.0);
    require(Matrix(0, 0).inverse().rows() == 0);
    const auto diagonal = A.diagonal();
    require(diagonal.size() == 2 && diagonal[0] == 1 && diagonal[1] == 5);
    requireThrows<std::invalid_argument>([&] { (void)A.determinant(); });
    requireThrows<std::invalid_argument>([&] { (void)A.inverse(); });
    requireThrows<std::invalid_argument>([&] { (void)A.rank(-1); });

    Matrix copy = A;
    copy(0, 0) = 10.0;
    require(A(0, 0) == 1.0 && copy(0, 0) == 10.0);
    copy = B;
    requireEqual(copy, B);
    Matrix moved = std::move(copy);
    requireEqual(moved, B);
    require(copy.rows() == 0 && copy.cols() == 0);
    copy = A;
    requireEqual(copy, A);

    requireEqual(Matrix(2, 0) * Matrix(0, 3), Matrix(2, 3));
    require(Matrix(0, 0).norm() == 0.0);
    requireThrows<std::invalid_argument>([&] { (void)(A + B); });
    requireThrows<std::invalid_argument>([&] { (void)(A - B); });
    requireThrows<std::invalid_argument>([&] { (void)(A * A); });
    requireThrows<std::invalid_argument>([&] { (void)(A * Vector{1, 2}); });
    requireThrows<std::invalid_argument>([&] { (void)A.trace(); });
    requireThrows<std::invalid_argument>([] { (void)Matrix{{1, 2}, {3}}; });
    requireThrows<std::out_of_range>([&] { (void)A(0, 3); });
    requireThrows<std::out_of_range>([&] { (void)A(2, 0); });
    requireThrows<std::length_error>([] {
        (void)Matrix(std::numeric_limits<std::size_t>::max(), 2);
    });
}
