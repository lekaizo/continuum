# Continuum

An early-stage C++ computational physics engine for numerical PDEs and engineering simulation.

The current implementation provides dynamically sized real-valued vectors, dense matrices and CSR sparse matrices, as an educational foundation for numerical linear algebra.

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

Dense matrices are appropriate for small educational problems. Large FEM/FVM systems benefit from sparse storage and dedicated solvers.

## Sparse Matrix (CSR)

The sparse matrix stores only nonzero entries, using row offsets, column indices
and values. Assembly accepts zero-based triplets (row, column, value), sorts
coordinates, sums repeated contributions and removes exact zeros.

~~~cpp
#include "continuum/SparseMatrix.hpp"

continuum::SparseMatrix A(3, 3, {
    {0, 0, 2.0}, {0, 1, -1.0},
    {1, 0, -1.0}, {1, 1, 2.0}, {1, 2, -1.0},
    {2, 1, -1.0}, {2, 2, 2.0}
});
continuum::Vector x{1.0, 2.0, 3.0};
auto b = A * x; // {0, 0, 4}
auto d = A.diagonal();
auto At = A.transpose();
~~~

- Storage: O(rows + nnz).
- Matrix-vector product: O(rows + nnz).
- Element lookup: binary search within a row.
- Transpose: O(rows + cols + nnz).
- Assembly from t triplets sorts in O(t log t) with sufficient temporary memory.
- The sparsity pattern is fixed after assembly; construct a new matrix to change it.

This is a foundation for the sparse linear systems arising in FDM, FVM and FEM.

## Build and test

Requires CMake 3.16+ and a C++20 compiler.

~~~sh
cmake -S . -B build
cmake --build build
ctest --test-dir build -C Debug --output-on-failure
~~~
