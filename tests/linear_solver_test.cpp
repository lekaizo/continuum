#include "continuum/LinearSolver.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace continuum;

void require(bool condition) {
    if (!condition) throw std::runtime_error("Linear solver test failed.");
}

template <typename Exception, typename Function>
void requireThrows(Function function) {
    bool rejected = false;
    try { function(); } catch (const Exception&) { rejected = true; }
    require(rejected);
}

void requireNear(const Vector& actual, const Vector& expected, double tolerance = 1e-7) {
    require(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
        require(std::abs(actual[i] - expected[i]) <= tolerance);
}

int main() {
    // Row pivoting is essential here (initial pivot is zero).
    const Matrix dense{{0, 2, 1}, {1, -2, -3}, {2, 3, 1}};
    const Vector exact{1, 2, -1};
    const Vector rhs = dense * exact;
    requireNear(gaussianElimination(dense, rhs), exact, 1e-12);
    requireNear(gaussianElimination(Matrix{{1e-20}}, Vector{2e-20}), Vector{2}, 1e-12);
    require(gaussianElimination(Matrix(0, 0), Vector(0)).size() == 0);
    requireThrows<std::runtime_error>([] {
        (void)gaussianElimination(Matrix{{1, 2}, {2, 4}}, Vector{1, 2});
    });

    // SPD tridiagonal Poisson matrix.
    const SparseMatrix A(3, 3, {
        {0, 0, 2}, {0, 1, -1}, {1, 0, -1}, {1, 1, 2},
        {1, 2, -1}, {2, 1, -1}, {2, 2, 2}
    });
    const Vector x{1, 2, 3};
    const Vector b{0, 0, 4};
    SolverOptions options;
    options.relativeTolerance = 1e-12;
    options.absoluteTolerance = 1e-12;
    for (const auto& solution : {
            jacobi(A, b, options), gaussSeidel(A, b, options),
            conjugateGradient(A, b, options)}) {
        require(solution.converged());
        require(solution.iterations > 0 && solution.iterations <= options.maxIterations);
        requireNear(solution.solution, x, 1e-10);
        require(std::abs(solution.residualNorm - (b - A * solution.solution).norm()) < 1e-12);
        require(solution.residualNorm <= 4e-12);
    }
    require(conjugateGradient(A, b, options).iterations <= 3);
    options.initialGuess = x;
    require(jacobi(A, b, options).iterations == 0);
    require(gaussSeidel(A, b, options).iterations == 0);
    require(conjugateGradient(A, b, options).iterations == 0);
    options.initialGuess = Vector{2, 3, 4};
    requireNear(conjugateGradient(A, b, options).solution, x);
    options.initialGuess.reset();

    // One sweep distinguishes the simultaneous and sequential updates.
    options.maxIterations = 1;
    const auto j = jacobi(A, b, options);
    require(j.status == SolverStatus::MaxIterations && j.iterations == 1);
    requireNear(j.solution, Vector{0, 0, 2});
    const Vector otherRhs{2, 0, 0};
    requireNear(jacobi(A, otherRhs, options).solution, Vector{1, 0, 0});
    requireNear(gaussSeidel(A, otherRhs, options).solution, Vector{1, .5, .25});
    require(conjugateGradient(A, b, options).status == SolverStatus::MaxIterations);
    options.maxIterations = 0;
    require(jacobi(A, b, options).iterations == 0);
    require(gaussSeidel(A, b, options).status == SolverStatus::MaxIterations);
    require(conjugateGradient(A, b, options).status == SolverStatus::MaxIterations);

    const Vector zero(3);
    require(jacobi(A, zero).converged());
    require(gaussSeidel(A, zero).converged());
    require(conjugateGradient(A, zero).converged());
    require(conjugateGradient(SparseMatrix(0, 0), Vector(0)).converged());
    const SparseMatrix negative(1, 1, {{0, 0, -1}});
    require(conjugateGradient(negative, Vector{1}).status == SolverStatus::Breakdown);
    const SparseMatrix zeroDiagonal(2, 2, {{0, 1, 1}, {1, 0, 1}});
    requireThrows<std::invalid_argument>([&] { (void)jacobi(zeroDiagonal, Vector{1, 1}); });
    requireThrows<std::invalid_argument>([&] { (void)gaussSeidel(zeroDiagonal, Vector{1, 1}); });
    requireThrows<std::invalid_argument>([&] { (void)conjugateGradient(A, Vector{1}); });
    requireThrows<std::invalid_argument>([] {
        (void)gaussianElimination(Matrix(2, 3), Vector(2));
    });
    requireThrows<std::invalid_argument>([] {
        (void)jacobi(SparseMatrix(2, 3), Vector(2));
    });
    options.relativeTolerance = -1;
    requireThrows<std::invalid_argument>([&] { (void)jacobi(A, b, options); });
    options = SolverOptions{};
    options.initialGuess = Vector{1};
    requireThrows<std::invalid_argument>([&] { (void)conjugateGradient(A, b, options); });
    requireThrows<std::invalid_argument>([&] {
        (void)jacobi(A, Vector{0, 0, std::numeric_limits<double>::infinity()});
    });
}
