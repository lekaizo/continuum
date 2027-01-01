#pragma once

#include "continuum/Vector.hpp"

#include <cstddef>
#include <initializer_list>
#include <vector>

namespace continuum {

// Dense real-valued matrix with contiguous row-major storage.
class Matrix {
public:
    Matrix(std::size_t rows, std::size_t cols, double value = 0.0);
    Matrix(std::initializer_list<std::initializer_list<double>> rows);

    Matrix(const Matrix&) = default;
    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(Matrix other) noexcept;

    [[nodiscard]] std::size_t rows() const noexcept;
    [[nodiscard]] std::size_t cols() const noexcept;
    double& operator()(std::size_t row, std::size_t col);
    const double& operator()(std::size_t row, std::size_t col) const;

    [[nodiscard]] Matrix operator+(const Matrix& other) const;
    [[nodiscard]] Matrix operator-(const Matrix& other) const;
    [[nodiscard]] Matrix operator*(double scalar) const;
    [[nodiscard]] Matrix operator*(const Matrix& other) const;
    [[nodiscard]] Vector operator*(const Vector& vector) const;

    [[nodiscard]] Matrix transpose() const;
    [[nodiscard]] double trace() const;
    [[nodiscard]] double determinant() const;
    [[nodiscard]] Matrix inverse() const;
    [[nodiscard]] std::size_t rank(double relativeTolerance = 1e-12) const;
    [[nodiscard]] Vector diagonal() const;
    [[nodiscard]] double norm() const; // Frobenius norm
    [[nodiscard]] static Matrix identity(std::size_t size);

private:
    std::size_t rows_;
    std::size_t cols_;
    std::vector<double> values_;

    [[nodiscard]] std::size_t index(std::size_t row, std::size_t col) const;
    void checkShape(const Matrix& other) const;
};

[[nodiscard]] Matrix operator*(double scalar, const Matrix& matrix);

} // namespace continuum
