#include "continuum/EigenAnalysis.hpp"

#include <cmath>
#include <stdexcept>

using namespace continuum;

void require(bool yes) { if(!yes) throw std::runtime_error("Eigenanalysis test failed."); }
void near(Complex a,Complex b,double tol=1e-6) { require(std::abs(a-b)<=tol); }
void check(const Matrix& A,const std::vector<Complex>& expected) {
    auto found=eigenvalues(A);
    require(found.size()==expected.size());
    std::vector<bool> used(found.size());
    for(auto root:expected) {
        bool match=false;
        for(std::size_t i=0;i<found.size();++i)
            if(!used[i]&&std::abs(found[i]-root)<1e-6) { used[i]=true; match=true; break; }
        require(match);
    }
}
void diagonalization(const Matrix& A) {
    auto R=analyzeEigen(A);
    require(R.diagonalizable);
    require(R.independentVectors==A.rows());
    require(R.reconstructionResidual<1e-6);
    require(R.relativeResidual<1e-6);
    for(const auto& space:R.spaces)
        for(double residual:space.relativeResiduals) require(residual<1e-6);
}

int main() {
    const Matrix A{{4,0,2},{0,4,0},{0,0,1}};
    check(A,{4,4,1});
    auto c=characteristicPolynomial(A);
    near(c[0],1); near(c[1],-9); near(c[2],24); near(c[3],-16);
    auto repeated=analyzeEigen(A);
    require(repeated.diagonalizable);
    require(repeated.spaces.size()==2);
    require(repeated.spaces[1].algebraicMultiplicity==2);
    require(repeated.spaces[1].basis.size()==2);
    diagonalization(A);
    const Matrix repeatedDense{{3,-1,-1},{-1,3,-1},{-1,-1,3}};
    check(repeatedDense,{1,4,4});
    diagonalization(repeatedDense);
    const Matrix complexBlock{{0,-1,0},{1,0,0},{0,0,3}};
    check(complexBlock,{Complex{0,1},Complex{0,-1},3});
    diagonalization(complexBlock);
    diagonalization(Matrix(3,3));
    diagonalization(Matrix::identity(3)*2);
    const Matrix J{{2,1,0},{0,2,1},{0,0,2}};
    check(J,{2,2,2});
    auto defective=analyzeEigen(J);
    require(!defective.diagonalizable && defective.independentVectors==1);
    const Matrix rotation{{0,-1},{1,0}};
    check(rotation,{Complex{0,1},Complex{0,-1}});
    diagonalization(rotation);
    const Matrix nonsymmetric{{0,0,6},{1,0,-11},{0,1,6}};
    check(nonsymmetric,{1,2,3});
    diagonalization(nonsymmetric);
    const Matrix mixed{{0,0,-2},{1,0,-1},{0,1,2}};
    // det(lambda I-A) = lambda^3 - 2 lambda^2 + lambda + 2
    auto roots=eigenvalues(mixed);
    for(auto root:roots) near(root*root*root-2.0*root*root+root+2.0,0,1e-5);
    diagonalization(mixed);
    const Matrix symmetric{{2,-1,0},{-1,2,-1},{0,-1,2}};
    check(symmetric,{2-std::sqrt(2.0),2,2+std::sqrt(2.0)});
    diagonalization(symmetric);
    require(eigenspace(A,4).size()==2);
    require(eigenspace(A,10).empty());
    check(Matrix{{-3}},{-3});
    diagonalization(Matrix{{1e-100,0},{0,2e-100}});
    diagonalization(Matrix{{1e100,0},{0,2e100}});
    require(eigenspace(Matrix{{0,0},{0,0}},0).size()==2);
    bool threw=false;
    try { (void)eigenvalues(Matrix(2,3)); } catch(const std::invalid_argument&) { threw=true; }
    require(threw);
}
