#include "continuum/Matrix.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace continuum {
namespace {

std::size_t checkedSize(std::size_t rows, std::size_t cols) {
    if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::length_error("Matrix dimensions are too large.");
    }
    return rows * cols;
}

} // namespace

Matrix::Matrix(std::size_t rows, std::size_t cols, double value)
    : rows_(rows), cols_(cols), values_(checkedSize(rows, cols), value) {}

Matrix::Matrix(std::initializer_list<std::initializer_list<double>> rows)
    : Matrix(rows.size(), rows.size() == 0 ? 0 : rows.begin()->size()) {
    std::size_t i = 0;
    for (const auto& row : rows) {
        if (row.size() != cols_) {
            throw std::invalid_argument("Matrix rows must have equal length.");
        }
        for (double value : row) {
            values_[i++] = value;
        }
    }
}

Matrix::Matrix(Matrix&& other) noexcept
    : rows_(std::exchange(other.rows_, 0)),
      cols_(std::exchange(other.cols_, 0)),
      values_(std::move(other.values_)) {
    other.values_.clear();
}

Matrix& Matrix::operator=(Matrix other) noexcept {
    std::swap(rows_, other.rows_);
    std::swap(cols_, other.cols_);
    values_.swap(other.values_);
    return *this;
}

std::size_t Matrix::rows() const noexcept {
    return rows_;
}

std::size_t Matrix::cols() const noexcept {
    return cols_;
}

std::size_t Matrix::index(std::size_t row, std::size_t col) const {
    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range("Matrix index out of range.");
    }
    return row * cols_ + col;
}

double& Matrix::operator()(std::size_t row, std::size_t col) {
    return values_[index(row, col)];
}

const double& Matrix::operator()(std::size_t row, std::size_t col) const {
    return values_[index(row, col)];
}

void Matrix::checkShape(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument("Matrix dimensions must match.");
    }
}

Matrix Matrix::operator+(const Matrix& other) const {
    checkShape(other);
    Matrix result(rows_, cols_);
    for (std::size_t i = 0; i < values_.size(); ++i) {
        result.values_[i] = values_[i] + other.values_[i];
    }
    return result;
}

Matrix Matrix::operator-(const Matrix& other) const {
    checkShape(other);
    Matrix result(rows_, cols_);
    for (std::size_t i = 0; i < values_.size(); ++i) {
        result.values_[i] = values_[i] - other.values_[i];
    }
    return result;
}

Matrix Matrix::operator*(double scalar) const {
    Matrix result(rows_, cols_);
    for (std::size_t i = 0; i < values_.size(); ++i) {
        result.values_[i] = scalar * values_[i];
    }
    return result;
}

Matrix operator*(double scalar, const Matrix& matrix) {
    return matrix * scalar;
}

Matrix Matrix::operator*(const Matrix& other) const {
    if (cols_ != other.rows_) {
        throw std::invalid_argument("Incompatible matrix product dimensions.");
    }

    Matrix result(rows_, other.cols_);
    // i-k-j order traverses rows of the right operand and result contiguously.
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t k = 0; k < cols_; ++k) {
            const double aik = values_[i * cols_ + k];
            for (std::size_t j = 0; j < other.cols_; ++j) {
                result.values_[i * other.cols_ + j] +=
                    aik * other.values_[k * other.cols_ + j];
            }
        }
    }
    return result;
}

Vector Matrix::operator*(const Vector& vector) const {
    if (cols_ != vector.size()) {
        throw std::invalid_argument("Incompatible matrix-vector dimensions.");
    }

    Vector result(rows_);
    for (std::size_t i = 0; i < rows_; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < cols_; ++j) {
            sum += values_[i * cols_ + j] * vector[j];
        }
        result[i] = sum;
    }
    return result;
}

Matrix Matrix::transpose() const {
    Matrix result(cols_, rows_);
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t j = 0; j < cols_; ++j) {
            result.values_[j * rows_ + i] = values_[i * cols_ + j];
        }
    }
    return result;
}

double Matrix::trace() const {
    if (rows_ != cols_) {
        throw std::invalid_argument("Trace requires a square matrix.");
    }

    double result = 0.0;
    for (std::size_t i = 0; i < rows_; ++i) {
        result += values_[i * cols_ + i];
    }
    return result;
}

double Matrix::norm() const {
    double result = 0.0;
    for (double value : values_) {
        result = std::hypot(result, value);
    }
    return result;
}

Matrix Matrix::identity(std::size_t size) {
    Matrix result(size, size);
    for (std::size_t i = 0; i < size; ++i) {
        result(i, i) = 1.0;
    }
    return result;
}

namespace {

void validateFinite(const Matrix& A) {
    for (std::size_t i = 0; i < A.rows(); ++i)
        for (std::size_t j = 0; j < A.cols(); ++j)
            if (!std::isfinite(A(i, j)))
                throw std::invalid_argument("Matrix entries must be finite.");
}

double finiteValue(double x) {
    if (!std::isfinite(x))
        throw std::overflow_error("Non-finite matrix elimination result.");
    return x;
}

std::size_t pivotRow(const Matrix& A, std::size_t start, std::size_t col) {
    std::size_t pivot = start;
    for (std::size_t i = start + 1; i < A.rows(); ++i)
        if (std::abs(A(i, col)) > std::abs(A(pivot, col))) pivot = i;
    return pivot;
}

void swapRows(Matrix& A, std::size_t i, std::size_t j) {
    if (i != j)
        for (std::size_t k = 0; k < A.cols(); ++k)
            std::swap(A(i, k), A(j, k));
}

void eliminateBelow(Matrix& U, std::size_t row, std::size_t col) {
    for (std::size_t i = row + 1; i < U.rows(); ++i) {
        const double factor = U(i, col) / U(row, col);
        U(i, col) = 0.0;
        for (std::size_t j = col + 1; j < U.cols(); ++j)
            U(i, j) = finiteValue(U(i, j) - factor * U(row, j));
    }
}

} // namespace

double Matrix::determinant() const {
    if (rows_ != cols_) throw std::invalid_argument("Determinant requires a square matrix.");
    validateFinite(*this);
    Matrix U = *this;
    // Accumulate the pivot product as mantissa and exponent to avoid
    // unnecessary intermediate overflow/underflow.
    double mantissa = 1.0;
    long long exponent = 0;
    for (std::size_t k = 0; k < rows_; ++k) {
        const std::size_t pivot = pivotRow(U, k, k);
        if (U(pivot, k) == 0.0) return 0.0;
        if (pivot != k) {
            swapRows(U, pivot, k);
            mantissa = -mantissa;
        }
        int e = 0, correction = 0;
        mantissa *= std::frexp(U(k, k), &e);
        mantissa = std::frexp(mantissa, &correction);
        exponent += static_cast<long long>(e) + correction;
        eliminateBelow(U, k, k);
    }
    if (exponent > std::numeric_limits<double>::max_exponent)
        throw std::overflow_error("Determinant exceeds floating-point range.");
    if (exponent < std::numeric_limits<double>::min_exponent -
                       std::numeric_limits<double>::digits)
        return std::copysign(0.0, mantissa);
    return finiteValue(std::ldexp(mantissa, static_cast<int>(exponent)));
}

Matrix Matrix::inverse() const {
    if (rows_ != cols_) throw std::invalid_argument("Inverse requires a square matrix.");
    validateFinite(*this);
    Matrix U = *this;
    Matrix result = identity(rows_);
    for (std::size_t k = 0; k < rows_; ++k) {
        const std::size_t pivot = pivotRow(U, k, k);
        if (U(pivot, k) == 0.0) throw std::runtime_error("Singular matrix has no inverse.");
        swapRows(U, pivot, k);
        swapRows(result, pivot, k);
        const double d = U(k, k);
        for (std::size_t j = 0; j < rows_; ++j) {
            U(k, j) = finiteValue(U(k, j) / d);
            result(k, j) = finiteValue(result(k, j) / d);
        }
        for (std::size_t i = 0; i < rows_; ++i) {
            if (i == k) continue;
            const double factor = U(i, k);
            if (factor == 0.0) continue;
            for (std::size_t j = 0; j < rows_; ++j) {
                U(i, j) = finiteValue(U(i, j) - factor * U(k, j));
                result(i, j) = finiteValue(result(i, j) - factor * result(k, j));
            }
            U(i, k) = 0.0;
        }
    }
    return result;
}

std::size_t Matrix::rank(double relativeTolerance) const {
    if (!std::isfinite(relativeTolerance) || relativeTolerance < 0.0)
        throw std::invalid_argument("Rank tolerance must be finite and nonnegative.");
    validateFinite(*this);
    double scale = 0.0;
    for (double v : values_) scale = std::max(scale, std::abs(v));
    if (scale == 0.0) return 0;
    Matrix U = *this;
    for (double& v : U.values_) v /= scale;
    std::size_t count = 0;
    for (std::size_t j = 0; j < cols_ && count < rows_; ++j) {
        const std::size_t pivot = pivotRow(U, count, j);
        if (std::abs(U(pivot, j)) <= relativeTolerance) continue;
        swapRows(U, pivot, count);
        eliminateBelow(U, count, j);
        ++count;
    }
    return count;
}

Vector Matrix::diagonal() const {
    Vector d(std::min(rows_, cols_));
    for (std::size_t i = 0; i < d.size(); ++i) d[i] = (*this)(i, i);
    return d;
}

} // namespace continuum
