#include "continuum/Preconditioner.hpp"

#include <cmath>
#include <stdexcept>

namespace continuum {

JacobiPreconditioner::JacobiPreconditioner(const SparseMatrix& A)
    : diagonal_(A.diagonal()) {
    if (A.rows() != A.cols()) {
        throw std::invalid_argument("Jacobi preconditioner requires a square matrix.");
    }
    for (std::size_t i = 0; i < diagonal_.size(); ++i) {
        if (!(diagonal_[i] > 0.0) || !std::isfinite(diagonal_[i])) {
            throw std::invalid_argument("Jacobi preconditioner for PCG requires a positive finite diagonal.");
        }
    }
}

std::size_t JacobiPreconditioner::size() const noexcept {
    return diagonal_.size();
}

Vector JacobiPreconditioner::apply(const Vector& residual) const {
    if (residual.size() != size()) {
        throw std::invalid_argument("Preconditioner residual dimension mismatch.");
    }
    Vector z(size());
    for (std::size_t i = 0; i < size(); ++i) {
        if (!std::isfinite(residual[i])) {
            throw std::invalid_argument("Preconditioner residual must be finite.");
        }
        z[i] = residual[i] / diagonal_[i];
        if (!std::isfinite(z[i])) {
            throw std::overflow_error("Non-finite Jacobi preconditioner result.");
        }
    }
    return z;
}

} // namespace continuum
