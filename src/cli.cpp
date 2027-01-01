#include "continuum/LinearSolver.hpp"
#include "continuum/EigenAnalysis.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace continuum;

namespace {

struct EndOfInput {};
struct Back {};
constexpr std::size_t denseLimit = 100;
constexpr std::size_t vectorLimit = 10000;
constexpr std::size_t tripletLimit = 100000;

std::string line(const std::string& prompt) {
    std::cout << prompt << std::flush;
    std::string s;
    if (!std::getline(std::cin, s)) throw EndOfInput{};
    const auto first = s.find_first_not_of(" \t\r");
    if (first == std::string::npos) return "";
    s = s.substr(first, s.find_last_not_of(" \t\r") - first + 1);
    if (s == "back") throw Back{};
    return s;
}

std::size_t integer(const std::string& prompt, std::size_t min, std::size_t max,
                    bool useDefault = false, std::size_t defaultValue = 0) {
    while (true) {
        const std::string s = line(prompt);
        if (s.empty() && useDefault) return defaultValue;
        std::istringstream in(s);
        long long value;
        std::string extra;
        if (in >> value && !(in >> extra) && value >= 0 &&
            static_cast<unsigned long long>(value) >= min &&
            static_cast<unsigned long long>(value) <= max)
            return static_cast<std::size_t>(value);
        std::cout << "Enter an integer from " << min << " to " << max << ".\n";
    }
}

double scalar(const std::string& prompt, bool nonnegative = false,
              bool useDefault = false, double defaultValue = 0.0) {
    while (true) {
        const std::string s = line(prompt);
        if (s.empty() && useDefault) return defaultValue;
        std::istringstream in(s);
        double value;
        std::string extra;
        if (in >> value && !(in >> extra) && std::isfinite(value) &&
            (!nonnegative || value >= 0.0)) return value;
        std::cout << "Enter a finite" << (nonnegative ? " nonnegative" : "") << " number.\n";
    }
}

Vector readVector(std::size_t n, const std::string& name) {
    while (true) {
        std::istringstream in(line(name + " (" + std::to_string(n) + " numbers, space-separated): "));
        Vector v(n);
        bool valid = true;
        for (std::size_t i = 0; i < n; ++i) {
            if (!(in >> v[i]) || !std::isfinite(v[i])) { valid = false; break; }
        }
        std::string extra;
        if (valid && !(in >> extra)) return v;
        std::cout << "Please enter exactly " << n << " finite numbers.\n";
    }
}

Matrix readMatrix(std::size_t rows, std::size_t cols, const std::string& name) {
    std::cout << "Enter " << name << " (" << rows << " x " << cols << "), one row at a time.\n";
    Matrix A(rows, cols);
    for (std::size_t i = 0; i < rows; ++i) {
        Vector row = readVector(cols, "Row " + std::to_string(i + 1));
        for (std::size_t j = 0; j < cols; ++j) A(i, j) = row[j];
    }
    return A;
}

SparseMatrix readSparse(std::size_t rows, std::size_t cols) {
    std::cout << "Enter CSR triplets: row column value (1-based indices).\n"
              << "Duplicate coordinates are summed; exact zeros are omitted.\n";
    const auto count = integer("Number of triplets: ", 0, tripletLimit);
    std::vector<SparseMatrix::Triplet> entries;
    entries.reserve(count);
    while (entries.size() < count) {
        std::istringstream in(line("Triplet " + std::to_string(entries.size() + 1) + ": "));
        long long row, col;
        double value;
        std::string extra;
        if (in >> row >> col >> value && !(in >> extra) && row > 0 && col > 0 &&
            static_cast<unsigned long long>(row) <= rows &&
            static_cast<unsigned long long>(col) <= cols && std::isfinite(value)) {
            entries.push_back({static_cast<std::size_t>(row - 1),
                               static_cast<std::size_t>(col - 1), value});
        } else {
            std::cout << "Invalid triplet. Row: 1.." << rows << ", column: 1.." << cols
                      << "; value must be finite.\n";
        }
    }
    return SparseMatrix(rows, cols, std::move(entries));
}

void show(const Vector& v, const std::string& name = "Result") {
    std::cout << name << " = [";
    const auto count = std::min<std::size_t>(v.size(), 30);
    for (std::size_t i = 0; i < count; ++i)
        std::cout << (i ? ", " : "") << v[i];
    if (v.size() > count) std::cout << ", ... (" << v.size() << " entries)";
    std::cout << "]\n";
}

void show(const Matrix& A, const std::string& name = "Result") {
    std::cout << name << " (" << A.rows() << " x " << A.cols() << "):\n";
    for (std::size_t i = 0; i < A.rows(); ++i) {
        std::cout << "[";
        for (std::size_t j = 0; j < A.cols(); ++j) std::cout << (j ? "  " : "") << A(i, j);
        std::cout << "]\n";
    }
}

void showSparse(const SparseMatrix& A) {
    std::cout << "Matrix: " << A.rows() << " x " << A.cols()
              << " | Nonzeros: " << A.nonZeros() << "\n";
    std::cout << "Row  Column  Value\n";
    std::size_t printed = 0;
    const auto& offsets = A.rowOffsets();
    const auto& columns = A.columnIndices();
    const auto& values = A.values();
    for (std::size_t i = 0; i < A.rows() && printed < 50; ++i) {
        for (std::size_t k = offsets[i]; k < offsets[i + 1] && printed < 50; ++k, ++printed)
            std::cout << i + 1 << "    " << columns[k] + 1 << "    " << values[k] << "\n";
    }
    if (printed < A.nonZeros()) std::cout << "... remaining entries omitted.\n";
}

template <typename T>
void showArray(const std::vector<T>& values, const std::string& label) {
    std::cout << label << " = [";
    const auto count = std::min<std::size_t>(values.size(), 50);
    for (std::size_t i = 0; i < count; ++i) std::cout << (i ? ", " : "") << values[i];
    if (values.size() > count) std::cout << ", ...";
    std::cout << "]\n";
}

Vector cross(const Vector& a, const Vector& b) {
    if (a.size() != 3 || b.size() != 3) throw std::invalid_argument("Cross product requires 3D vectors.");
    return Vector{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

Vector unit(const Vector& v) {
    const double n = v.norm();
    if (n == 0 || !std::isfinite(n)) throw std::invalid_argument("Cannot normalize a zero vector or non-finite norm.");
    Vector u(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) u[i] = v[i] / n;
    return u;
}

void vectors() {
    auto n = integer("Vector dimension: ", 1, vectorLimit);
    Vector a = readVector(n, "Vector a");
    while (true) {
        std::cout << "\n--- VECTOR OPERATIONS ---\n";
        show(a, "a");
        std::cout << "1 Add           2 Subtract       3 Dot product\n"
                  << "4 Scalar multiply   5 Euclidean norm   6 Normalize\n"
                  << "7 Cross product (3D)   8 Angle (degrees)   9 Distance\n"
                  << "10 Enter new vector   0 Main menu\n";
        const auto choice = integer("Choose: ", 0, 10);
        if (choice == 0) return;
        try {
            switch (choice) {
                case 1: show(a + readVector(n, "Vector b"), "a + b"); break;
                case 2: show(a - readVector(n, "Vector b"), "a - b"); break;
                case 3: { const auto b = readVector(n, "Vector b"); std::cout << "Dot product = " << a.dot(b) << "\n"; break; }
                case 4: show(a * scalar("Scalar k: "), "k * a"); break;
                case 5: std::cout << "Euclidean norm = " << a.norm() << "\n"; break;
                case 6: show(unit(a), "Unit vector"); break;
                case 7:
                    if (n != 3) throw std::invalid_argument("Cross product requires 3D vectors.");
                    show(cross(a, readVector(n, "Vector b")), "a x b"); break;
                case 8: {
                    const auto b = readVector(n, "Vector b");
                    const double angle = std::acos(std::clamp(unit(a).dot(unit(b)), -1.0, 1.0));
                    std::cout << "Angle = " << angle * 180.0 / std::acos(-1.0) << " degrees\n"; break;
                }
                case 9: { const auto b = readVector(n, "Vector b"); std::cout << "Distance = " << (a-b).norm() << "\n"; break; }
                case 10: { const auto newN = integer("Vector dimension: ", 1, vectorLimit); a = readVector(newN, "Vector a"); n = newN; break; }
            }
        } catch (const std::exception& e) { std::cout << "Error: " << e.what() << "\n"; }
    }
}

void eigenMenu(const Matrix& A);

void matrices() {
    auto rows = integer("Number of rows: ", 1, denseLimit);
    auto cols = integer("Number of columns: ", 1, denseLimit);
    Matrix A = readMatrix(rows, cols, "A");
    while (true) {
        std::cout << "\n--- DENSE MATRIX OPERATIONS ---\n";
        show(A, "A");
        std::cout << "1 Determinant   2 Inverse        3 Rank\n"
                  << "4 Transpose     5 Trace          6 Frobenius norm\n"
                  << "7 Add           8 Subtract       9 Matrix product\n"
                  << "10 Matrix-vector product   11 Scalar multiply\n"
                  << "12 Diagonal    13 Identity matrix    14 Enter new matrix\n"
                  << "15 Eigenvalue analysis\n"
                  << "0 Main menu\n";
        const auto choice = integer("Choose: ", 0, 15);
        if (choice == 0) return;
        try {
            switch (choice) {
                case 1: { const double d = A.determinant(); std::cout << "Determinant = " << d << "\n"; break; }
                case 2: { const Matrix inv = A.inverse(); show(inv, "Inverse"); std::cout << "Inverse residual ||A*A^-1-I||_F = " << (A*inv-Matrix::identity(rows)).norm() << "\n"; break; }
                case 3: { const auto tol = scalar("Relative pivot tolerance [1e-12]: ", true, true, 1e-12); std::cout << "Numerical rank = " << A.rank(tol) << "\n"; break; }
                case 4: show(A.transpose(), "Transpose"); break;
                case 5: { const double t = A.trace(); std::cout << "Trace = " << t << "\n"; break; }
                case 6: std::cout << "Frobenius norm = " << A.norm() << "\n"; break;
                case 7: show(A + readMatrix(rows, cols, "B"), "A + B"); break;
                case 8: show(A - readMatrix(rows, cols, "B"), "A - B"); break;
                case 9: { const auto p = integer("Columns of B (rows must match columns of A): ", 1, denseLimit); show(A * readMatrix(cols, p, "B"), "A * B"); break; }
                case 10: show(A * readVector(cols, "Vector x"), "A * x"); break;
                case 11: show(A * scalar("Scalar k: "), "k * A"); break;
                case 12: show(A.diagonal(), "Diagonal"); break;
                case 13: show(Matrix::identity(integer("Identity dimension: ", 1, denseLimit)), "Identity"); break;
                case 14: { const auto r = integer("Number of rows: ", 1, denseLimit); const auto c = integer("Number of columns: ", 1, denseLimit); A = readMatrix(r, c, "A"); rows = r; cols = c; break; }
                case 15: eigenMenu(A); break;
            }
        } catch (const std::exception& e) { std::cout << "Error: " << e.what() << "\n"; }
    }
}

void sparseMatrices() {
    auto rows = integer("Number of rows: ", 1, vectorLimit);
    auto cols = integer("Number of columns: ", 1, vectorLimit);
    SparseMatrix A = readSparse(rows, cols);
    while (true) {
        std::cout << "\n--- SPARSE MATRIX OPERATIONS ---\n";
        showSparse(A);
        std::cout << "1 Matrix-vector product   2 Diagonal   3 Transpose\n"
                  << "4 CSR arrays (0-based)   5 Density   6 Enter new matrix\n"
                  << "0 Main menu\n";
        const auto choice = integer("Choose: ", 0, 6);
        if (!choice) return;
        try {
            switch (choice) {
                case 1: show(A * readVector(cols, "Vector x"), "A * x"); break;
                case 2: show(A.diagonal(), "Diagonal"); break;
                case 3: std::cout << "Transpose:\n"; showSparse(A.transpose()); break;
                case 4: showArray(A.rowOffsets(), "Row offsets"); showArray(A.columnIndices(), "Column indices"); showArray(A.values(), "Values"); break;
                case 5: std::cout << "Density = " << 100.0 * A.nonZeros() / (static_cast<double>(rows)*cols) << "%\n"; break;
                case 6: { const auto r = integer("Number of rows: ", 1, vectorLimit); const auto c = integer("Number of columns: ", 1, vectorLimit); A = readSparse(r,c); rows = r; cols = c; break; }
            }
        } catch (const std::exception& e) { std::cout << "Error: " << e.what() << "\n"; }
    }
}

SparseMatrix toSparse(const Matrix& A) {
    std::vector<SparseMatrix::Triplet> entries;
    for (std::size_t i = 0; i < A.rows(); ++i)
        for (std::size_t j = 0; j < A.cols(); ++j)
            if (A(i,j) != 0.0) entries.push_back({i,j,A(i,j)});
    return SparseMatrix(A.rows(), A.cols(), std::move(entries));
}

SolverOptions readOptions(std::size_t n) {
    SolverOptions options;
    options.maxIterations = integer("Maximum iterations [1000]: ", 0, 100000, true, 1000);
    options.relativeTolerance = scalar("Relative tolerance [1e-8]: ", true, true, 1e-8);
    options.absoluteTolerance = scalar("Absolute tolerance [1e-12]: ", true, true, 1e-12);
    if (integer("Initial guess: 0 zero (default), 1 custom [0]: ", 0, 1, true, 0))
        options.initialGuess = readVector(n, "Initial guess");
    return options;
}

void displaySolution(const SparseMatrix& A, const Vector& b, const SolverResult& r) {
    show(r.solution, "Solution x");
    std::cout << "Status: " << (r.converged() ? "Converged" :
        r.status == SolverStatus::MaxIterations ? "Maximum iterations reached" : "Numerical breakdown") << "\n"
              << "Iterations: " << r.iterations << "\n"
              << "Residual norm ||b-A*x||_2 = " << r.residualNorm << "\n";
    const double bn = b.norm();
    if (bn > 0 && std::isfinite(bn)) std::cout << "Relative residual = " << r.residualNorm / bn << "\n";
    if (A.rows() <= 30) show(A*r.solution, "A * x");
}

void solveSystem(const SparseMatrix& A, const Vector& b, const Matrix* dense = nullptr) {
    while (true) {
        std::cout << "\n--- SOLVE A*x = b ---\n";
        if (dense) show(*dense, "A"); else showSparse(A);
        show(b, "b");
        std::cout << "1 Gaussian elimination (dense only)\n"
                  << "2 Jacobi            3 Gauss-Seidel\n"
                  << "4 Conjugate Gradient (SPD)\n"
                  << "5 Preconditioned CG (SPD, Jacobi)\n"
                  << "0 Main menu\n";
        const auto choice = integer("Choose solver: ", 0, 5);
        if (!choice) return;
        try {
            if (choice == 1) {
                if (!dense) throw std::invalid_argument("Gaussian elimination is available for dense input only.");
                const Vector x = gaussianElimination(*dense, b);
                const double residual = (b - (*dense)*x).norm();
                std::cout << "Direct solution (partial pivoting)\n";
                show(x, "Solution x");
                std::cout << "Residual norm ||b-A*x||_2 = " << residual << "\n";
                show((*dense)*x, "A * x");
                continue;
            }
            if (choice >= 4)
                std::cout << "CG/PCG require a symmetric positive definite matrix; this property is not certified.\n";
            auto options = readOptions(A.rows());
            if (choice == 2) displaySolution(A, b, jacobi(A,b,options));
            if (choice == 3) displaySolution(A, b, gaussSeidel(A,b,options));
            if (choice == 4) displaySolution(A, b, conjugateGradient(A,b,options));
            if (choice == 5) {
                JacobiPreconditioner M(A);
                displaySolution(A, b, preconditionedConjugateGradient(A,b,M,options));
            }
        } catch (const std::exception& e) { std::cout << "Error: " << e.what() << "\n"; }
    }
}

void systems() {
    std::cout << "1 Dense matrix (all solvers)\n2 Sparse triplets (iterative solvers)\n0 Main menu\n";
    const auto type = integer("Input type: ", 0, 2);
    if (!type) return;
    const auto n = integer("Number of unknowns: ", 1, type == 1 ? denseLimit : vectorLimit);
    if (type == 1) {
        const Matrix A = readMatrix(n,n,"A");
        const Vector b = readVector(n,"Right-hand side b");
        solveSystem(toSparse(A),b,&A);
    } else {
        const SparseMatrix A = readSparse(n,n);
        const Vector b = readVector(n,"Right-hand side b");
        solveSystem(A,b);
    }
}

std::string complexText(Complex z) {
    std::ostringstream out;
    out << std::setprecision(10);
    if (z.imag()==0) out << z.real();
    else if(z.real()==0) out << z.imag() << "i";
    else out << z.real() << (z.imag()<0?" - ":" + ") << std::abs(z.imag()) << "i";
    return out.str();
}

void showComplex(const ComplexVector& v, const std::string& name) {
    std::cout << name << " = [";
    for(std::size_t i=0;i<v.size();++i) std::cout << (i?", ":"") << complexText(v[i]);
    std::cout << "]\n";
}

void showComplexMatrix(const ComplexMatrix& A,const std::string& name) {
    std::cout << name << " (" << A.size() << " x " << A.front().size() << "):\n";
    for(const auto& row:A) {
        std::cout << "[";
        for(std::size_t j=0;j<row.size();++j) std::cout << (j?"  ":"") << complexText(row[j]);
        std::cout << "]\n";
    }
}

void showSpaces(const EigenAnalysis& result,bool vectors) {
    for(const auto& space:result.spaces) {
        std::cout << "lambda = " << complexText(space.eigenvalue)
                  << " | Algebraic multiplicity: " << space.algebraicMultiplicity
                  << " | Geometric multiplicity (numerical): " << space.basis.size() << "\n";
        if(vectors) {
            for(std::size_t i=0;i<space.basis.size();++i) {
                showComplex(space.basis[i],"Basis vector "+std::to_string(i+1));
                std::cout << "Relative eigenvector residual = " << space.relativeResiduals[i] << "\n";
            }
            if(space.basis.empty()) std::cout << "No verified basis found at this tolerance.\n";
        }
    }
}

void eigenMenu(const Matrix& A) {
    if (A.rows()!=A.cols() || A.rows()>30)
        throw std::invalid_argument("Eigenanalysis requires a square matrix of size 1..30.");
    double tolerance=1e-7;
    std::optional<EigenAnalysis> cached;
    auto analysis=[&]() -> const EigenAnalysis& {
        if(!cached) cached=analyzeEigen(A,tolerance);
        return *cached;
    };
    while(true) {
        std::cout << "\n--- EIGENVALUE ANALYSIS ---\n";
        show(A,"A");
        std::cout << "Numerical results; multiplicities and diagonalizability depend on tolerance.\n"
                  << "1 Eigenvalues        2 Eigenvectors / bases\n"
                  << "3 Characteristic polynomial det(lambda*I-A)\n"
                  << "4 Eigenspaces and multiplicities   5 Diagonalizability (over C)\n"
                  << "6 Change-of-basis matrix P      7 Diagonal matrix D\n"
                  << "8 Inverse P                     9 Verify AP=PD and A=PDP^-1\n"
                  << "10 Eigenspace for a supplied eigenvalue   11 Set tolerance\n"
                  << "0 Back\n";
        const auto choice=integer("Choose: ",0,11);
        if(!choice) return;
        try {
            if(choice==1) { showComplex(eigenvalues(A),"Eigenvalues (with multiplicity)"); continue; }
            if(choice==3) {
                auto c=characteristicPolynomial(A);
                std::cout << "P(lambda) = ";
                bool first=true;
                for(std::size_t i=0;i<c.size();++i) {
                    if(c[i]==0) continue;
                    if(!first) std::cout << (c[i]<0?" - ":" + ");
                    else if(c[i]<0) std::cout << "-";
                    first=false;
                    std::cout << std::abs(c[i]);
                    const auto power=c.size()-1-i;
                    if(power) std::cout << "*lambda";
                    if(power>1) std::cout << "^" << power;
                }
                std::cout << "\nCoefficients (descending): [";
                for(std::size_t i=0;i<c.size();++i) std::cout << (i?", ":"") << c[i];
                std::cout << "]\n";
                continue;
            }
            if(choice==10) {
                const double re=scalar("Real part of lambda: ");
                const double im=scalar("Imaginary part [0]: ",false,true,0);
                const auto basis=eigenspace(A,Complex{re,im},tolerance);
                std::cout << "Numerical eigenspace dimension: " << basis.size() << "\n";
                for(std::size_t i=0;i<basis.size();++i)
                    showComplex(basis[i],"Basis vector "+std::to_string(i+1));
                continue;
            }
            if(choice==11) {
                const double t=scalar("Relative tolerance (0 < t < 1): ",true);
                if(t<=0||t>=1) throw std::invalid_argument("Tolerance must be between 0 and 1.");
                tolerance=t; cached.reset(); continue;
            }
            const auto& R=analysis();
            if(choice==2 || choice==4) { showSpaces(R,choice==2); continue; }
            if(choice==5) {
                showSpaces(R,false);
                if(R.diagonalizable) {
                    const bool allReal=std::all_of(R.spaces.begin(),R.spaces.end(),[](const EigenSpace& e){return e.eigenvalue.imag()==0;});
                    std::cout << "Numerically diagonalizable over C: yes\n"
                              << "Numerically diagonalizable over R: " << (allReal?"yes":"no (complex eigenvalues)") << "\n";
                } else std::cout << "Numerical diagonalization not established (insufficient or ill-conditioned eigenbasis).\n";
                continue;
            }
            if(!R.diagonalizable) {
                std::cout << "Cannot form a verified diagonalization at this tolerance.\n";
                continue;
            }
            if(choice==6) showComplexMatrix(R.P,"P (eigenvectors in columns)");
            if(choice==7) showComplexMatrix(R.D,"D");
            if(choice==8) showComplexMatrix(R.inverseP,"P inverse");
            if(choice==9) {
                std::cout << "Relative AP-PD residual = " << R.relativeResidual << "\n"
                          << "Relative reconstruction residual A-PDP^-1 = " << R.reconstructionResidual << "\n"
                          << "Frobenius condition estimate of P = " << R.conditionEstimate << "\n";
            }
        } catch(const std::exception& e) { std::cout << "Error: " << e.what() << "\n"; }
    }
}

void example() {
    std::cout << "Example: 1D Poisson equation, three interior nodes.\n"
              << "The expected solution is [1, 2, 3]. Choose any solver and compare.\n";
    const Matrix A{{2,-1,0},{-1,2,-1},{0,-1,2}};
    solveSystem(toSparse(A),Vector{0,0,4},&A);
}

} // namespace

int main() {
    std::cout << std::setprecision(10)
              << "========================================\n"
              << "  CONTINUUM | Numerical Computing CLI  \n"
              << "========================================\n"
              << "Enter menu numbers; type back at any prompt to return to the main menu.\n";
    try {
        while (true) {
            try {
                std::cout << "\nMAIN MENU\n"
                          << "1 Vectors\n2 Dense matrices\n3 Sparse matrices (CSR)\n"
                          << "4 Linear systems A*x = b\n5 Ready-made Poisson example\n6 Eigenvalue analysis\n0 Exit\n";
                switch (integer("Choose: ", 0, 6)) {
                    case 0: std::cout << "Goodbye!\n"; return 0;
                    case 1: vectors(); break;
                    case 2: matrices(); break;
                    case 3: sparseMatrices(); break;
                    case 4: systems(); break;
                    case 5: example(); break;
                    case 6: { const auto n=integer("Square matrix dimension: ",1,30); eigenMenu(readMatrix(n,n,"A")); break; }
                }
            } catch (const Back&) { std::cout << "Returned to main menu.\n"; }
            catch (const std::exception& e) { std::cout << "Error: " << e.what() << "\n"; }
        }
    } catch (const EndOfInput&) {
        std::cout << "\nEnd of input. Goodbye!\n";
    }
    return 0;
}
