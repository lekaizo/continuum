#pragma once

#include "continuum/Matrix.hpp"
#include "continuum/SparseMatrix.hpp"
#include "continuum/Preconditioner.hpp"

#include <optional>

namespace continuum {

enum class SolverStatus { Converged, MaxIterations, Breakdown };

struct SolverOptions {
    std::size_t maxIterations = 1000;
    double relativeTolerance = 1e-8;
    double absoluteTolerance = 1e-12;
    std::optional<Vector> initialGuess;
};

struct SolverResult {
    Vector solution;
    std::size_t iterations;
    double residualNorm;
    SolverStatus status;

    [[nodiscard]] bool converged() const noexcept {
        return status == SolverStatus::Converged;
    }
};

// Dense Gaussian elimination with partial pivoting.
// Throws on a zero pivot or non-finite arithmetic.
[[nodiscard]] Vector gaussianElimination(const Matrix& A, const Vector& b);

// Stationary methods require a nonzero diagonal; convergence is not guaranteed.
[[nodiscard]] SolverResult jacobi(const SparseMatrix& A, const Vector& b,
                                  const SolverOptions& options = {});
[[nodiscard]] SolverResult gaussSeidel(const SparseMatrix& A, const Vector& b,
                                       const SolverOptions& options = {});

// Requires a real symmetric positive-definite matrix (caller responsibility).
[[nodiscard]] SolverResult conjugateGradient(const SparseMatrix& A, const Vector& b,
                                             const SolverOptions& options = {});

// Requires both A and the fixed preconditioner M to be SPD.
// The preconditioner is borrowed only for the duration of the solve.
[[nodiscard]] SolverResult preconditionedConjugateGradient(
    const SparseMatrix& A, const Vector& b, const Preconditioner& M,
    const SolverOptions& options = {});

} // namespace continuum
