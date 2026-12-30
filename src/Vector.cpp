#include "continuum/Vector.hpp"

#include <cmath>
#include <stdexcept>

namespace continuum {

Vector::Vector(std::size_t size, double value)
    : values_(size, value) {}

Vector::Vector(std::initializer_list<double> values)
    : values_(values) {}

std::size_t Vector::size() const noexcept {
    return values_.size();
}

double& Vector::operator[](std::size_t index) {
    return values_.at(index);
}

const double& Vector::operator[](std::size_t index) const {
    return values_.at(index);
}

void Vector::checkSize(const Vector& other) const {
    if (size() != other.size()) {
        throw std::invalid_argument("Vector dimensions must match.");
    }
}

Vector Vector::operator+(const Vector& other) const {
    checkSize(other);
    Vector result(size());
    for (std::size_t i = 0; i < size(); ++i) {
        result[i] = values_[i] + other[i];
    }
    return result;
}

Vector Vector::operator-(const Vector& other) const {
    checkSize(other);
    Vector result(size());
    for (std::size_t i = 0; i < size(); ++i) {
        result[i] = values_[i] - other[i];
    }
    return result;
}

Vector Vector::operator*(double scalar) const {
    Vector result(size());
    for (std::size_t i = 0; i < size(); ++i) {
        result[i] = scalar * values_[i];
    }
    return result;
}

double Vector::dot(const Vector& other) const {
    checkSize(other);
    double result = 0.0;
    for (std::size_t i = 0; i < size(); ++i) {
        result += values_[i] * other[i];
    }
    return result;
}

double Vector::norm() const {
    double result = 0.0;
    for (double value : values_) {
        result = std::hypot(result, value);
    }
    return result;
}

} // namespace continuum
