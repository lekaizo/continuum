#include "continuum/LinearSolver.hpp"
#include "continuum/Preconditioner.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace continuum;

void require(bool condition) {
    if (!condition) throw std::runtime_error("Preconditioner test failed.");
}

template <typename Exception, typename Function>
void requireThrows(Function function) {
    bool rejected = false;
    try { function(); } catch (const Exception&) { rejected = true; }
    require(rejected);
}

void requireNear(const Vector& actual, const Vector& expected, double tolerance = 1e-8) {
    require(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
        require(std::abs(actual[i] - expected[i]) <= tolerance);
}

class Identity final : public Preconditioner {
public:
    explicit Identity(std::size_t n) : n_(n) {}
    std::size_t size() const noexcept override { return n_; }
    Vector apply(const Vector& r) const override { return r; }
private:
    std::size_t n_;
};

class Negative final : public Preconditioner {
public:
    std::size_t size() const noexcept override { return 3; }
    Vector apply(const Vector& r) const override { return r * -1.0; }
};

int main() {
    const SparseMatrix A(3, 3, {
        {0, 0, 2}, {0, 1, -1}, {1, 0, -1}, {1, 1, 5},
        {1, 2, -2}, {2, 1, -2}, {2, 2, 20}
    });
    const JacobiPreconditioner M(A);
    require(M.size() == 3);
    requireNear(M.apply(Vector{4, 10, 60}), Vector{2, 2, 3}, 1e-12);
    requireNear(M.apply(Vector{0, -10, 20}), Vector{0, -2, 1}, 1e-12);

    const Vector exact{1, 2, 3};
    const Vector b = A * exact;
    SolverOptions options;
    options.relativeTolerance = 1e-12;
    options.absoluteTolerance = 1e-12;
    const auto pcg = preconditionedConjugateGradient(A, b, M, options);
    require(pcg.converged() && pcg.iterations <= 3);
    requireNear(pcg.solution, exact);
    require(std::abs(pcg.residualNorm - (b - A * pcg.solution).norm()) < 1e-12);
    require(pcg.residualNorm <= options.relativeTolerance * b.norm());

    const auto cg = conjugateGradient(A, b, options);
    const auto identityCG = preconditionedConjugateGradient(A, b, Identity(3), options);
    require(cg.converged() && identityCG.converged());
    require(cg.iterations == identityCG.iterations);
    requireNear(cg.solution, identityCG.solution, 1e-12);

    // Deliberately scaled diagonal SPD system: Jacobi makes M^{-1} A = I.
    const SparseMatrix scaled(4, 4, {
        {0, 0, 1}, {1, 1, 16}, {2, 2, 256}, {3, 3, 4096}
    });
    const Vector scaledExact{1, -2, 3, -1};
    const Vector scaledB = scaled * scaledExact;
    const auto unconditioned = conjugateGradient(scaled, scaledB, options);
    const auto conditioned = preconditionedConjugateGradient(
        scaled, scaledB, JacobiPreconditioner(scaled), options);
    require(unconditioned.converged() && conditioned.converged());
    require(conditioned.iterations == 1);
    require(unconditioned.iterations > conditioned.iterations);
    requireNear(conditioned.solution, scaledExact, 1e-12);

    options.initialGuess = exact;
    require(preconditionedConjugateGradient(A, b, M, options).iterations == 0);
    options.initialGuess = Vector{2, 1, 0};
    requireNear(preconditionedConjugateGradient(A, b, M, options).solution, exact);
    options.initialGuess.reset();
    options.maxIterations = 0;
    const auto zeroBudget = preconditionedConjugateGradient(A, b, M, options);
    require(zeroBudget.status == SolverStatus::MaxIterations && zeroBudget.iterations == 0);
    require(preconditionedConjugateGradient(A, Vector(3), M).converged());
    require(preconditionedConjugateGradient(A, b, Negative{}).status == SolverStatus::Breakdown);

    const SparseMatrix empty(0, 0);
    const JacobiPreconditioner emptyM(empty);
    require(emptyM.apply(Vector(0)).size() == 0);
    require(preconditionedConjugateGradient(empty, Vector(0), emptyM).converged());

    requireThrows<std::invalid_argument>([&] { (void)M.apply(Vector(2)); });
    requireThrows<std::invalid_argument>([&] {
        (void)preconditionedConjugateGradient(A, b, Identity(2));
    });
    requireThrows<std::invalid_argument>([] {
        (void)JacobiPreconditioner(SparseMatrix(1, 2, {{0, 0, 1}}));
    });
    requireThrows<std::invalid_argument>([] {
        (void)JacobiPreconditioner(SparseMatrix(2, 2, {{0, 0, 1}}));
    });
    requireThrows<std::invalid_argument>([] {
        (void)JacobiPreconditioner(SparseMatrix(1, 1, {{0, 0, -1}}));
    });
    requireThrows<std::invalid_argument>([] {
        (void)JacobiPreconditioner(SparseMatrix(1, 1, {
            {0, 0, std::numeric_limits<double>::infinity()}
        }));
    });
    const SparseMatrix tiny(1, 1, {{0, 0, 1e-300}});
    const JacobiPreconditioner tinyM(tiny);
    requireThrows<std::overflow_error>([&] { (void)tinyM.apply(Vector{1e300}); });
    require(preconditionedConjugateGradient(tiny, Vector{1e300}, tinyM).status ==
            SolverStatus::Breakdown);
}
