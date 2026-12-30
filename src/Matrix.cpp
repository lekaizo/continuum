#include "continuum/Matrix.hpp"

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

} // namespace continuum
