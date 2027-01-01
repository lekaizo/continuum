#include "continuum/LinearSolver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace continuum {
namespace {

void checkDimensions(std::size_t rows, std::size_t cols, const Vector& b) {
    if (rows != cols || rows != b.size()) {
        throw std::invalid_argument("Linear solver requires a square matrix and matching RHS.");
    }
}

bool finite(const Vector& v) {
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

double norm(const Vector& v) {
    double result = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) return std::numeric_limits<double>::infinity();
        result = std::hypot(result, v[i]);
    }
    return result;
}

double checked(double value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("Non-finite arithmetic in Gaussian elimination.");
    }
    return value;
}

struct InitialState {
    Vector x;
    double tolerance;
};

InitialState initialize(const SparseMatrix& A, const Vector& b, const SolverOptions& o) {
    checkDimensions(A.rows(), A.cols(), b);
    if (!std::isfinite(o.relativeTolerance) || o.relativeTolerance < 0.0 ||
        !std::isfinite(o.absoluteTolerance) || o.absoluteTolerance < 0.0) {
        throw std::invalid_argument("Solver tolerances must be finite and nonnegative.");
    }
    if (!finite(b) || !std::all_of(A.values().begin(), A.values().end(),
                                      [](double v) { return std::isfinite(v); })) {
        throw std::invalid_argument("Linear solver inputs must be finite.");
    }
    Vector x = o.initialGuess.value_or(Vector(b.size()));
    if (x.size() != b.size() || !finite(x)) {
        throw std::invalid_argument("Invalid solver initial guess.");
    }
    const double rhsNorm = norm(b);
    if (!std::isfinite(rhsNorm)) throw std::invalid_argument("Right-hand side norm overflow.");
    const double tolerance = std::max(o.absoluteTolerance, o.relativeTolerance * rhsNorm);
    if (!std::isfinite(tolerance)) {
        throw std::invalid_argument("Non-finite convergence threshold.");
    }
    return {std::move(x), tolerance};
}

SolverResult result(Vector x, std::size_t iteration, double residual, SolverStatus status) {
    return {std::move(x), iteration, residual, status};
}

SolverResult stationary(const SparseMatrix& A, const Vector& b,
                        const SolverOptions& options, bool sequential) {
    auto [x, tolerance] = initialize(A, b, options);
    const Vector diagonal = A.diagonal();
    for (std::size_t i = 0; i < diagonal.size(); ++i) {
        if (diagonal[i] == 0.0) {
            throw std::invalid_argument("Stationary solver requires a nonzero diagonal.");
        }
    }
    double residual = norm(b - A * x);
    if (!std::isfinite(residual))
        return result(std::move(x), 0, residual, SolverStatus::Breakdown);
    if (residual <= tolerance)
        return result(std::move(x), 0, residual, SolverStatus::Converged);

    const auto& offsets = A.rowOffsets();
    const auto& columns = A.columnIndices();
    const auto& values = A.values();
    Vector next = x;
    for (std::size_t iteration = 0; iteration < options.maxIterations; ++iteration) {
        // In Gauss-Seidel, earlier rows already have their new values.
        // In Jacobi, every row reads exclusively from the previous iterate.
        for (std::size_t i = 0; i < A.rows(); ++i) {
            double sum = b[i];
            for (std::size_t k = offsets[i]; k < offsets[i + 1]; ++k) {
                const std::size_t j = columns[k];
                if (j != i)
                    sum -= values[k] * (sequential ? next[j] : x[j]);
            }
            next[i] = sum / diagonal[i];
        }
        residual = norm(b - A * next);
        if (!finite(next) || !std::isfinite(residual))
            return result(std::move(next), iteration + 1, residual, SolverStatus::Breakdown);
        if (residual <= tolerance)
            return result(std::move(next), iteration + 1, residual, SolverStatus::Converged);
        x = next;
    }
    return result(std::move(x), options.maxIterations, residual, SolverStatus::MaxIterations);
}

} // namespace

Vector gaussianElimination(const Matrix& A, const Vector& b) {
    checkDimensions(A.rows(), A.cols(), b);
    if (!finite(b)) throw std::invalid_argument("Non-finite right-hand side.");
    Matrix U = A;
    Vector rhs = b;
    const std::size_t n = A.rows();
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (!std::isfinite(U(i, j))) throw std::invalid_argument("Non-finite matrix entry.");
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t pivot = k;
        for (std::size_t i = k + 1; i < n; ++i)
            if (std::abs(U(i, k)) > std::abs(U(pivot, k))) pivot = i;
        if (U(pivot, k) == 0.0) throw std::runtime_error("Singular matrix: zero pivot.");
        if (pivot != k) {
            for (std::size_t j = k; j < n; ++j) std::swap(U(k, j), U(pivot, j));
            std::swap(rhs[k], rhs[pivot]);
        }
        for (std::size_t i = k + 1; i < n; ++i) {
            const double factor = U(i, k) / U(k, k);
            U(i, k) = 0.0;
            for (std::size_t j = k + 1; j < n; ++j)
                U(i, j) = checked(U(i, j) - factor * U(k, j));
            rhs[i] = checked(rhs[i] - factor * rhs[k]);
        }
    }
    Vector x(n);
    for (std::size_t i = n; i > 0;) {
        --i;
        double sum = rhs[i];
        for (std::size_t j = i + 1; j < n; ++j)
            sum = checked(sum - U(i, j) * x[j]);
        x[i] = checked(sum / U(i, i));
    }
    return x;
}

SolverResult jacobi(const SparseMatrix& A, const Vector& b, const SolverOptions& options) {
    return stationary(A, b, options, false);
}

SolverResult gaussSeidel(const SparseMatrix& A, const Vector& b, const SolverOptions& options) {
    return stationary(A, b, options, true);
}

namespace {

SolverResult solveCG(const SparseMatrix& A, const Vector& b,
                     const Preconditioner* M, const SolverOptions& options) {
    auto [x, tolerance] = initialize(A, b, options);
    if (M && M->size() != A.rows()) {
        throw std::invalid_argument("Preconditioner dimension mismatch.");
    }
    Vector r = b - A * x;
    double residual = norm(r);
    if (!std::isfinite(residual))
        return result(std::move(x), 0, residual, SolverStatus::Breakdown);
    if (residual <= tolerance)
        return result(std::move(x), 0, residual, SolverStatus::Converged);
    if (options.maxIterations == 0)
        return result(std::move(x), 0, residual, SolverStatus::MaxIterations);

    const auto apply = [M](const Vector& v) {
        Vector z = M ? M->apply(v) : v;
        if (z.size() != v.size())
            throw std::invalid_argument("Preconditioner returned an invalid dimension.");
        return z;
    };

    std::size_t completed = 0;
    try {
        Vector z = apply(r);
        Vector p = z;
        double rho = r.dot(z);

        for (std::size_t iteration = 0; iteration < options.maxIterations; ++iteration) {
            if (!(rho > 0.0) || !std::isfinite(rho) || !finite(p))
                return result(std::move(x), completed, residual, SolverStatus::Breakdown);
            const Vector Ap = A * p;
            const double curvature = p.dot(Ap);
            if (!(curvature > 0.0) || !std::isfinite(curvature))
                return result(std::move(x), completed, residual, SolverStatus::Breakdown);
            const double alpha = rho / curvature;
            if (!std::isfinite(alpha))
                return result(std::move(x), completed, residual, SolverStatus::Breakdown);

            x = x + p * alpha;
            r = r - Ap * alpha;
            completed = iteration + 1;
            // Always report and test the true (unpreconditioned) residual.
            residual = norm(b - A * x);
            if (!finite(x) || !std::isfinite(residual) || !finite(r))
                return result(std::move(x), completed, residual, SolverStatus::Breakdown);
            if (residual <= tolerance)
                return result(std::move(x), completed, residual, SolverStatus::Converged);
            if (completed == options.maxIterations)
                return result(std::move(x), completed, residual, SolverStatus::MaxIterations);

            z = apply(r);
            const double nextRho = r.dot(z);
            if (!(nextRho > 0.0) || !std::isfinite(nextRho))
                return result(std::move(x), completed, residual, SolverStatus::Breakdown);
            const double beta = nextRho / rho;
            if (!std::isfinite(beta))
                return result(std::move(x), completed, residual, SolverStatus::Breakdown);
            p = z + p * beta;
            rho = nextRho;
        }
    } catch (const std::overflow_error&) {
        return result(std::move(x), completed, residual, SolverStatus::Breakdown);
    }
    return result(std::move(x), completed, residual, SolverStatus::MaxIterations);
}

} // namespace

SolverResult conjugateGradient(const SparseMatrix& A, const Vector& b,
                               const SolverOptions& options) {
    return solveCG(A, b, nullptr, options);
}

SolverResult preconditionedConjugateGradient(const SparseMatrix& A, const Vector& b,
                                              const Preconditioner& M,
                                              const SolverOptions& options) {
    return solveCG(A, b, &M, options);
}

} // namespace continuum