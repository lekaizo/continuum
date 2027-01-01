#pragma once

#include "continuum/SparseMatrix.hpp"

namespace continuum {

// Represents the action of M^{-1}, not an explicitly assembled inverse.
// PCG requires M to be fixed, linear, symmetric and positive definite.
class Preconditioner {
public:
    virtual ~Preconditioner() = default;
    [[nodiscard]] virtual std::size_t size() const noexcept = 0;
    [[nodiscard]] virtual Vector apply(const Vector& residual) const = 0;
};

// M = diag(A). Owns a snapshot of the positive, finite diagonal.
// Construct again if matrix coefficients change.
class JacobiPreconditioner final : public Preconditioner {
public:
    explicit JacobiPreconditioner(const SparseMatrix& A);

    [[nodiscard]] std::size_t size() const noexcept override;
    [[nodiscard]] Vector apply(const Vector& residual) const override;

private:
    Vector diagonal_;
};

} // namespace continuum
