# Continuum

An early-stage C++ computational physics engine for numerical PDEs and engineering simulation.

The current implementation provides dynamically sized real-valued vectors and dense matrices, as an educational foundation for numerical linear algebra.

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

## Matrix

- Rectangular and square matrices with contiguous row-major storage.
- Zero-based element access, shape checks and dimension validation.
- Matrix addition, subtraction, scalar multiplication and matrix products.
- Matrix-vector multiplication, transpose, trace, Frobenius norm and identity matrices.

~~~cpp
#include "continuum/Matrix.hpp"

continuum::Matrix A{{1.0, 2.0}, {3.0, 4.0}};
continuum::Vector x{1.0, 2.0};
auto b = A * x; // {5, 11}
auto At = A.transpose();
auto I = continuum::Matrix::identity(2);
~~~

Dense matrices are appropriate for small educational problems. Large FEM/FVM systems will eventually need sparse storage and dedicated solvers.

## Build and test

Requires CMake 3.16+ and a C++20 compiler.

~~~sh
cmake -S . -B build
cmake --build build
ctest --test-dir build -C Debug --output-on-failure
~~~
