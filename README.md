# Continuum

An early-stage C++ computational physics engine for numerical PDEs and engineering simulation.

The current implementation provides dynamically sized real-valued vectors, dense matrices CSR sparse matrices and linear system solvers, as an educational foundation for numerical linear algebra.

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

## Linear system solvers

Solve real square systems A x = b, using the dense or CSR matrix types.

| Method | Matrix type | Requirements |
| --- | --- | --- |
| Gaussian elimination | Dense | Nonsingular; partial row pivoting |
| Jacobi | CSR | Nonzero diagonal; convergence depends on matrix |
| Gauss-Seidel | CSR | Nonzero diagonal; convergence depends on matrix |
| Conjugate Gradient | CSR | Symmetric positive definite (SPD) |
| Preconditioned Conjugate Gradient | CSR | SPD matrix and fixed SPD preconditioner |

~~~cpp
#include "continuum/LinearSolver.hpp"

continuum::SparseMatrix A(3, 3, {
    {0, 0, 2}, {0, 1, -1}, {1, 0, -1}, {1, 1, 2},
    {1, 2, -1}, {2, 1, -1}, {2, 2, 2}
});
continuum::Vector b{0, 0, 4};
continuum::SolverOptions options;
options.relativeTolerance = 1e-10;
auto result = continuum::conjugateGradient(A, b, options);
if (result.converged()) {
    auto x = result.solution; // approximately {1, 2, 3}
}
~~~

Iterative methods default to a zero initial guess (or set options.initialGuess).
They report the solution, completed iterations, true Euclidean residual norm,
and status (Converged, MaxIterations, or Breakdown). Convergence uses
max(absoluteTolerance, relativeTolerance * ||b||_2). CG assumes SPD;
it reports breakdown on nonpositive curvature or non-finite arithmetic, but
does not certify SPD. Its true residual is checked each iteration.
Jacobi and Gauss-Seidel operate directly on CSR entries; each iteration is
O(rows + nnz). CG also uses O(rows + nnz) work per iteration and O(rows)
auxiliary storage. Gaussian elimination returns a Vector, uses O(n^3) work
and O(n^2) storage, and throws on zero pivots or non-finite arithmetic.
It does not estimate conditioning or detect all nearly singular matrices.
All methods validate dimensions and finite inputs; invalid inputs throw.

## Preconditioners

The abstract Preconditioner interface provides size() and apply(r), representing
the action z = M^{-1} r without forming a dense inverse. The
JacobiPreconditioner owns the positive finite diagonal of a square CSR matrix;
each application divides residual entries by that diagonal in O(n) time
and uses O(n) auxiliary storage.

~~~cpp
#include "continuum/LinearSolver.hpp"

continuum::JacobiPreconditioner M(A);
auto result = continuum::preconditionedConjugateGradient(A, b, M, options);
~~~

PCG uses rho = r^T z and updates the search direction with the preconditioned
residual z. It retains the same stopping criterion and reports the norm of
the original (unpreconditioned) residual b - A*x. CG and PCG share the same
implementation; the original CG API remains unchanged. A and M must be
symmetric positive definite; the solver detects nonpositive curvature and
nonpositive r^T z but does not certify these properties. The preconditioner
must remain fixed throughout a solve and be rebuilt if its matrix diagonal
changes.

Jacobi is not guaranteed to accelerate every problem (a constant diagonal
only rescales the system). The regression tests compare CG and PCG on a
scaled diagonal SPD system, where Jacobi makes the preconditioned operator
the identity and PCG converges in one iteration. They also cover a coupled
SPD system, an identity preconditioner, invalid diagonals, dimension errors,
initial guesses, iteration limits and numerical breakdown.

## Build and test

Requires CMake 3.16+ and a C++20 compiler.

~~~sh
cmake -S . -B build
cmake --build build
ctest --test-dir build -C Debug --output-on-failure
~~~
