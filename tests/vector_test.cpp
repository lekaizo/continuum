#include "continuum/Vector.hpp"

#include <cmath>
#include <stdexcept>

using continuum::Vector;

void require(bool condition) {
    if (!condition) {
        throw std::runtime_error("Vector test failed.");
    }
}

int main() {
    const Vector a{3.0, 4.0};
    const Vector b{1.0, 2.0};
    require(a.size() == 2);
    require((a + b)[0] == 4.0 && (a + b)[1] == 6.0);
    require((a - b)[0] == 2.0 && (a - b)[1] == 2.0);
    require((a * 2.0)[0] == 6.0 && (a * 2.0)[1] == 8.0);
    require(a.dot(b) == 11.0);
    require(std::abs(a.norm() - 5.0) < 1e-12);

    Vector zero(3);
    require(zero.size() == 3 && zero.norm() == 0.0);
    zero[1] = 2.0;
    require(zero[1] == 2.0);

    bool rejected = false;
    try { (void)a.dot(zero); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);

    rejected = false;
    try { (void)a[2]; }
    catch (const std::out_of_range&) { rejected = true; }
    require(rejected);
}
