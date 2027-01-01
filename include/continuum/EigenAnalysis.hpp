#pragma once

#include "continuum/Matrix.hpp"

#include <complex>
#include <vector>

namespace continuum {

using Complex = std::complex<double>;
using ComplexVector = std::vector<Complex>;
// Row-major nested representation; P stores eigenvectors in columns.
using ComplexMatrix = std::vector<ComplexVector>;

struct EigenSpace {
    Complex eigenvalue;
    std::size_t algebraicMultiplicity;
    std::vector<ComplexVector> basis;
    std::vector<double> relativeResiduals;
};

struct EigenAnalysis {
    std::vector<EigenSpace> spaces;
    std::size_t dimension = 0;
    std::size_t independentVectors = 0;
    bool diagonalizable = false; // numerical assessment, not an exact proof
    ComplexMatrix P;
    ComplexMatrix D;
    ComplexMatrix inverseP;
    double relativeResidual = 0.0; // ||A*P-P*D||_F / max(||A||_F*||P||_F, tiny)
    double reconstructionResidual = 0.0; // ||A-P*D*P^-1||_F / ||A||_F
    double conditionEstimate = 0.0; // ||P||_F * ||P^-1||_F
};

// Coefficients in descending order of det(lambda*I - A).
[[nodiscard]] std::vector<double> characteristicPolynomial(const Matrix& A);

// Approximate eigenvalues of small real dense matrices, including complex pairs.
// Throws if the QR iteration fails to converge within its iteration limit.
[[nodiscard]] std::vector<Complex> eigenvalues(const Matrix& A);

// Numerical basis of ker(A-lambda*I); tolerance is relative to matrix scale.
[[nodiscard]] std::vector<ComplexVector> eigenspace(
    const Matrix& A, Complex lambda, double tolerance = 1e-7);

// Clusters nearby eigenvalues and computes a numerical eigenspace basis.
// Designed for small, reasonably scaled matrices; not a symbolic certificate.
[[nodiscard]] EigenAnalysis analyzeEigen(const Matrix& A, double tolerance = 1e-7);

} // namespace continuum
