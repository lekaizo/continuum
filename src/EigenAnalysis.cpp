#include "continuum/EigenAnalysis.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace continuum {
namespace {

constexpr std::size_t limit = 30;

double validate(const Matrix& A) {
    if (A.rows() != A.cols() || A.rows() == 0 || A.rows() > limit)
        throw std::invalid_argument("Eigenanalysis requires a square matrix of size 1..30.");
    double scale = 0;
    for (std::size_t i = 0; i < A.rows(); ++i)
        for (std::size_t j = 0; j < A.cols(); ++j) {
            if (!std::isfinite(A(i,j))) throw std::invalid_argument("Matrix entries must be finite.");
            scale = std::max(scale, std::abs(A(i,j)));
        }
    return scale;
}

void checkTolerance(double tolerance) {
    if (!std::isfinite(tolerance) || tolerance <= 0 || tolerance >= 1)
        throw std::invalid_argument("Eigenanalysis tolerance must be between 0 and 1.");
}

ComplexMatrix zeros(std::size_t n, std::size_t m) {
    return ComplexMatrix(n, ComplexVector(m));
}

ComplexMatrix identity(std::size_t n) {
    auto I = zeros(n,n);
    for (std::size_t i = 0; i < n; ++i) I[i][i] = 1.0;
    return I;
}

ComplexMatrix scaled(const Matrix& A, double scale) {
    auto B = zeros(A.rows(),A.cols());
    for (std::size_t i = 0; i < A.rows(); ++i)
        for (std::size_t j = 0; j < A.cols(); ++j)
            B[i][j] = A(i,j)/scale;
    return B;
}

double vectorNorm(const ComplexVector& v) {
    double n = 0;
    for (Complex a : v) n = std::hypot(n,std::abs(a));
    return n;
}

double frobenius(const ComplexMatrix& A) {
    double n = 0;
    for (const auto& row : A) n = std::hypot(n,vectorNorm(row));
    return n;
}

ComplexMatrix multiply(const ComplexMatrix& A, const ComplexMatrix& B) {
    auto C = zeros(A.size(), B.front().size());
    for (std::size_t i = 0; i < A.size(); ++i)
        for (std::size_t k = 0; k < B.size(); ++k)
            for (std::size_t j = 0; j < B.front().size(); ++j)
                C[i][j] += A[i][k]*B[k][j];
    return C;
}

ComplexMatrix difference(ComplexMatrix A, const ComplexMatrix& B) {
    for (std::size_t i = 0; i < A.size(); ++i)
        for (std::size_t j = 0; j < A[i].size(); ++j) A[i][j] -= B[i][j];
    return A;
}

// A unit Householder vector, H = I - 2*v*v^*. Zero segment is a no-op.
ComplexVector reflector(ComplexVector v) {
    const double n = vectorNorm(v);
    if (n == 0) return {};
    const Complex phase = std::abs(v[0]) == 0 ? Complex{1} : v[0]/std::abs(v[0]);
    v[0] += phase*n;
    const double vn = vectorNorm(v);
    for (auto& x : v) x /= vn;
    return v;
}

void leftReflect(ComplexMatrix& A, const ComplexVector& v, std::size_t first,
                 std::size_t colStart, std::size_t cols) {
    if (v.empty()) return;
    for (std::size_t j = colStart; j < cols; ++j) {
        Complex dot = 0;
        for (std::size_t i = 0; i < v.size(); ++i) dot += std::conj(v[i])*A[first+i][j];
        for (std::size_t i = 0; i < v.size(); ++i) A[first+i][j] -= 2.0*v[i]*dot;
    }
}

void rightReflect(ComplexMatrix& A, const ComplexVector& v, std::size_t first,
                  std::size_t rows) {
    if (v.empty()) return;
    for (std::size_t i = 0; i < rows; ++i) {
        Complex dot = 0;
        for (std::size_t j = 0; j < v.size(); ++j) dot += A[i][first+j]*v[j];
        for (std::size_t j = 0; j < v.size(); ++j) A[i][first+j] -= 2.0*dot*std::conj(v[j]);
    }
}

void hessenberg(ComplexMatrix& H) {
    const std::size_t n = H.size();
    for (std::size_t k = 0; k+2 < n; ++k) {
        ComplexVector v(n-k-1);
        for (std::size_t i = k+1; i < n; ++i) v[i-k-1] = H[i][k];
        v = reflector(std::move(v));
        leftReflect(H,v,k+1,k,n);
        rightReflect(H,v,k+1,n);
        for (std::size_t i = k+2; i < n; ++i) H[i][k] = 0;
    }
}

std::pair<Complex,Complex> roots2(Complex a, Complex b, Complex c, Complex d) {
    Complex mid = (a+d)*0.5;
    Complex half = (a-d)*0.5;
    Complex delta = std::sqrt(half*half + b*c);
    Complex r1 = mid+delta, r2 = mid-delta;
    // Avoid subtractive cancellation for a small root.
    const Complex det = a*d-b*c;
    if (std::abs(r1) > std::abs(r2) && std::abs(r1) > 0) r2 = det/r1;
    else if (std::abs(r2) > 0) r1 = det/r2;
    return {r1,r2};
}

void qrStep(ComplexMatrix& H, std::size_t m, Complex shift) {
    auto R = zeros(m,m), Q = identity(m);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) R[i][j] = H[i][j];
        R[i][i] -= shift;
    }
    for (std::size_t k = 0; k+1 < m; ++k) {
        ComplexVector v(m-k);
        for (std::size_t i = k; i < m; ++i) v[i-k] = R[i][k];
        v = reflector(std::move(v));
        leftReflect(R,v,k,k,m);
        rightReflect(Q,v,k,m);
        for (std::size_t i = k+1; i < m; ++i) R[i][k]=0;
    }
    auto next = multiply(R,Q);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) H[i][j] = (i > j+1 ? Complex{} : next[i][j]);
        H[i][i] += shift;
    }
}

std::size_t reduce(ComplexMatrix& B, std::size_t columns, double tol,
                   std::vector<std::size_t>& pivots) {
    const auto n = B.size();
    std::size_t r = 0;
    for (std::size_t j = 0; j < columns && r < n; ++j) {
        std::size_t p = r;
        for (std::size_t i = r+1; i < n; ++i)
            if (std::abs(B[i][j]) > std::abs(B[p][j])) p = i;
        if (std::abs(B[p][j]) <= tol) continue;
        std::swap(B[p],B[r]);
        const Complex pivot = B[r][j];
        for (auto& x : B[r]) x /= pivot;
        for (std::size_t i = 0; i < n; ++i) {
            if (i == r) continue;
            const Complex factor = B[i][j];
            for (std::size_t k = 0; k < B[i].size(); ++k) B[i][k] -= factor*B[r][k];
            B[i][j] = 0;
        }
        pivots.push_back(j);
        ++r;
    }
    return r;
}

ComplexMatrix inverse(const ComplexMatrix& P, double tolerance) {
    const std::size_t n = P.size();
    auto B = zeros(n,2*n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) B[i][j] = P[i][j];
        B[i][i+n] = 1;
    }
    std::vector<std::size_t> p;
    if (reduce(B,n,tolerance,p) != n) return {};
    auto result = zeros(n,n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) result[i][j] = B[i][j+n];
    return result;
}

double residual(const ComplexMatrix& B, Complex lambda, const ComplexVector& v) {
    ComplexVector r(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        for (std::size_t j = 0; j < v.size(); ++j) r[i] += B[i][j]*v[j];
        r[i] -= lambda*v[i];
    }
    const double denom = std::max(frobenius(B), std::abs(lambda))*vectorNorm(v);
    return denom == 0 ? vectorNorm(r) : vectorNorm(r)/denom;
}

} // namespace

std::vector<double> characteristicPolynomial(const Matrix& A) {
    const double scale = validate(A);
    const std::size_t n = A.rows();
    std::vector<double> coefficients(n+1,0);
    coefficients[0] = 1;
    if (scale == 0) return coefficients;
    using Real = long double;
    std::vector<std::vector<Real>> B(n,std::vector<Real>(n)), M=B;
    for (std::size_t i = 0; i < n; ++i) B[i][i]=1;
    Real power=1;
    for (std::size_t k = 1; k <= n; ++k) {
        for (auto& row : M) std::fill(row.begin(),row.end(),0);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t p = 0; p < n; ++p)
                    M[i][j] += (static_cast<Real>(A(i,p))/scale)*B[p][j];
        Real trace=0;
        for (std::size_t i=0;i<n;++i) trace+=M[i][i];
        const Real c=-trace/static_cast<Real>(k);
        power*=static_cast<Real>(scale);
        const Real value = c == 0 ? 0 : c*power;
        coefficients[k]=static_cast<double>(value);
        if (!std::isfinite(coefficients[k]))
            throw std::overflow_error("Characteristic polynomial coefficient out of range.");
        B=M;
        for (std::size_t i=0;i<n;++i) B[i][i]+=c;
    }
    return coefficients;
}

std::vector<Complex> eigenvalues(const Matrix& A) {
    const double scale = validate(A);
    const std::size_t n=A.rows();
    if (scale==0) return std::vector<Complex>(n);
    auto H=scaled(A,scale);
    hessenberg(H);
    std::vector<Complex> roots;
    std::size_t m=n, iterations=0, sinceDeflation=0;
    const double eps=64*std::numeric_limits<double>::epsilon();
    while (m) {
        if (m==1) { roots.push_back(H[0][0]); break; }
        if (std::abs(H[m-1][m-2]) <= eps*(std::abs(H[m-1][m-1])+std::abs(H[m-2][m-2])+1)) {
            roots.push_back(H[m-1][m-1]); --m; sinceDeflation=0; continue;
        }
        if (m==2) {
            auto [a,b]=roots2(H[0][0],H[0][1],H[1][0],H[1][1]);
            roots.push_back(a); roots.push_back(b); break;
        }
        if (++iterations > 3000*n) throw std::runtime_error("QR eigenvalue iteration did not converge.");
        auto [a,b]=roots2(H[m-2][m-2],H[m-2][m-1],H[m-1][m-2],H[m-1][m-1]);
        Complex shift=std::abs(a-H[m-1][m-1])<std::abs(b-H[m-1][m-1])?a:b;
        if (++sinceDeflation%30==0) shift=H[m-1][m-1]+Complex{0.1,0.07}*std::abs(H[m-1][m-2]);
        qrStep(H,m,shift);
    }
    for (auto& root:roots) {
        if (std::abs(root.imag()) <= 1e-12*std::max(1.0,std::abs(root.real()))) root=Complex(root.real(),0);
        root*=scale;
        if(!std::isfinite(root.real())||!std::isfinite(root.imag()))
            throw std::overflow_error("Eigenvalue out of range.");
    }
    std::sort(roots.begin(),roots.end(),[](Complex a,Complex b){
        return a.real()==b.real()?a.imag()<b.imag():a.real()<b.real();
    });
    return roots;
}

std::vector<ComplexVector> eigenspace(const Matrix& A, Complex lambda, double tolerance) {
    double scale=validate(A);
    checkTolerance(tolerance);
    if(!std::isfinite(lambda.real())||!std::isfinite(lambda.imag()))
        throw std::invalid_argument("Eigenvalue must be finite.");
    scale=std::max(scale,std::abs(lambda));
    if(!std::isfinite(scale)) throw std::overflow_error("Eigenvalue magnitude out of range.");
    if(scale==0) scale=1;
    auto B=scaled(A,scale);
    for(std::size_t i=0;i<A.rows();++i) B[i][i]-=lambda/scale;
    std::vector<std::size_t> pivots;
    reduce(B,A.cols(),tolerance,pivots);
    std::vector<ComplexVector> basis;
    for(std::size_t j=0;j<A.cols();++j) {
        if(std::find(pivots.begin(),pivots.end(),j)!=pivots.end()) continue;
        ComplexVector v(A.cols());
        v[j]=1;
        for(std::size_t k=0;k<pivots.size();++k) v[pivots[k]]=-B[k][j];
        const double norm=vectorNorm(v);
        if (!std::isfinite(norm)||norm==0) continue;
        for(auto& z:v) z/=norm;
        if(residual(scaled(A,scale),lambda/scale,v) <= 10*tolerance) basis.push_back(std::move(v));
    }
    return basis;
}

EigenAnalysis analyzeEigen(const Matrix& A,double tolerance) {
    double scale=validate(A);
    checkTolerance(tolerance);
    if(scale==0) scale=1;
    const auto values=eigenvalues(A);
    const auto B=scaled(A,scale);
    EigenAnalysis result;
    result.dimension=A.rows();
    std::vector<bool> used(values.size(),false);
    for(std::size_t i=0;i<values.size();++i) {
        if(used[i]) continue;
        Complex center=values[i]/scale;
        std::size_t count=1;
        used[i]=true;
        for(std::size_t j=i+1;j<values.size();++j) {
            if(!used[j]&&std::abs(values[j]/scale-values[i]/scale)<=tolerance) {
                center+=(values[j]/scale-center)/static_cast<double>(++count);
                used[j]=true;
            }
        }
        EigenSpace space{center*scale,count,eigenspace(A,center*scale,tolerance),{}};
        for(const auto& v:space.basis) space.relativeResiduals.push_back(residual(B,center,v));
        result.independentVectors+=space.basis.size();
        result.spaces.push_back(std::move(space));
    }
    const std::size_t n=A.rows();
    if(result.independentVectors!=n) return result;
    for(const auto& space:result.spaces)
        if(space.basis.size()!=space.algebraicMultiplicity) return result;
    auto P=zeros(n,n), D=zeros(n,n), scaledD=zeros(n,n);
    std::size_t col=0;
    for(const auto& space:result.spaces)
        for(const auto& v:space.basis) {
            for(std::size_t i=0;i<n;++i) P[i][col]=v[i];
            D[col][col]=space.eigenvalue;
            scaledD[col][col]=space.eigenvalue/scale;
            ++col;
        }
    auto inv=inverse(P,tolerance);
    if(inv.empty()) return result;
    const double normB=frobenius(B);
    result.relativeResidual=frobenius(difference(multiply(B,P),multiply(P,scaledD)))/std::max(normB*frobenius(P),1e-300);
    result.reconstructionResidual=frobenius(difference(B,multiply(multiply(P,scaledD),inv)))/std::max(normB,1e-300);
    result.conditionEstimate=frobenius(P)*frobenius(inv);
    if(!std::isfinite(result.reconstructionResidual)||result.reconstructionResidual>100*tolerance) return result;
    result.diagonalizable=true;
    result.P=std::move(P); result.D=std::move(D); result.inverseP=std::move(inv);
    return result;
}

} // namespace continuum
