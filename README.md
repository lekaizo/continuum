# Continuum

An early-stage C++ computational physics engine for numerical PDEs and engineering simulation.

Currently, the only implemented component is a dynamically sized real-valued vector class, intended as a small educational foundation for numerical linear algebra.

## Vector

- Element access with bounds checking.
- Vector addition and subtraction.
- Scalar multiplication, dot product and Euclidean norm.
- Dimension validation for binary vector operations.

~~~cpp
#include "continuum/Vector.hpp"

continuum::Vector a{3.0, 4.0};
continuum::Vector b{1.0, 2.0};
auto c = a + b;
double dot = a.dot(b);
double norm = a.norm();
~~~

## Build and test

Requires CMake 3.16+ and a C++20 compiler.

~~~sh
cmake -S . -B build
cmake --build build
ctest --test-dir build -C Debug --output-on-failure
~~~
