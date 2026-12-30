#pragma once

#include <cstddef>
#include <initializer_list>
#include <vector>

namespace continuum {

class Vector {
public:
    explicit Vector(std::size_t size, double value = 0.0);
    Vector(std::initializer_list<double> values);

    [[nodiscard]] std::size_t size() const noexcept;
    double& operator[](std::size_t index);
    const double& operator[](std::size_t index) const;

    [[nodiscard]] Vector operator+(const Vector& other) const;
    [[nodiscard]] Vector operator-(const Vector& other) const;
    [[nodiscard]] Vector operator*(double scalar) const;
    [[nodiscard]] double dot(const Vector& other) const;
    [[nodiscard]] double norm() const;

private:
    std::vector<double> values_;
    void checkSize(const Vector& other) const;
};

} // namespace continuum
